from pathlib import Path
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def load_image(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values

# If you want to load a model using multiple GPUs, please refer to the `Multiple GPUs` section.
path = 'OpenGVLab/InternVL2_5-4B'
model = AutoModel.from_pretrained(
    path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    use_flash_attn=True,
    trust_remote_code=True).eval().cuda()
tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)

img_dir = Path("imgs")
texts_dir = Path("texts")
texts_dir.mkdir(parents=True, exist_ok=True)

image_files = list(img_dir.glob("*.png"))  # or "*.jpg", "*.jpeg", etc.
# set the max number of tiles in `max_num`

for file in image_files:
    pixel_values = load_image(file, max_num=12).to(torch.bfloat16).cuda()
    generation_config = dict(max_new_tokens=1024, do_sample=True)

    # single-image single-round conversation (单图单轮对话)
    # question = '''
    #     <image>\nThis is a lecture slide about machine learning. First think about what topic this image
    #     is about and output a summary clearly.
    #     '''
    question = '''
    <image>
    這是一個違規廣告處罰案件。請把每一個案件的「項次」、「違規情節」及「罰則註記」都完整轉成文字，不可刪減任何字句。
    每頁可能有多個案件，請逐一處理，不要跳過，也不要省略或簡化內容。違規情節的文字必須 **完整呈現**，即使非常長也要一字不漏。
    ── 範例輸出格式（*請嚴格照這個 JSON 結構且**僅輸出有效 JSON***）──
    [
      {
        "項次": "1",
        "違規情節": "受處分人博崍媒體股份有限公司於網路刊登「蓉憶記膠囊 國家健康食品 3入組(共90粒-專利成分AIE2、提升思
        考力、靈活反應力、延緩衰老)（衛部健食字第A00345號）」健康食品廣告，內容述及略以：「…護腦專家…
        不忘記…忘記買…少買一樣…忘東忘西…護腦保健…神經內科醫師…專利成分AIE2，有效提升…反應力…記憶
        力…思考力…思緒保養…」等詞句，涉及虛偽、誇張，違反健康食品管理法第14條第1項規定，案經民眾於112
        年12月28日、113年3月18日及4月26日先後向新北市政府與臺北市政府單一陳情系統反映（案件編號：
        113W2289、113W2290）。"
        "罰則註記": "健康食品管理法第14條第1項"
      },
      {
        "項次": "2",
        "違規情節": "（第二個案件的違規情節）…",
        "罰則註記": "（第二個案件的罰則註記）"
      }
    ]
        '''
    response = model.chat(tokenizer, pixel_values, question, generation_config)
    print(f'response = {response}\n')
    #print(f'file = {file}')
    #print(f'User: {question}\nAssistant: {response}')
    # m = re.search(r'page-(\d+)\.png', str(file))
    # if m:
    #     num = int(m.group(1))
    #     response = response
    # else:
    #     logging.warning(f'failed to get the page num of {str(file)}')
    file_name = file.with_suffix('.txt').name
    text_file = texts_dir / file_name
    text_file.write_text(response)


