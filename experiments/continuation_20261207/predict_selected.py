"""Predict one image using the saved final-fusion-head checkpoint (research only)."""
import argparse
import importlib.util
import json
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path(__file__).with_name('best_model.pth'))
    parser.add_argument('--source', type=Path, default=Path(__file__).with_name('model_definition.py'))
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    spec = importlib.util.spec_from_file_location('multiscale_definition', args.source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.MultiScaleViTMIMOUNet(len(checkpoint['class_names']), pretrained=False,
                decoder_channels=config['decoder_channels'], fusion_dropout=config['fusion_dropout'])
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(args.device).eval()
    preprocess = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                 transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    with Image.open(args.image) as image:
        batch = preprocess(image.convert('RGB')).unsqueeze(0).to(args.device)
    with torch.inference_mode():
        logits, _, _ = model(batch)
        probabilities = logits[2].softmax(-1)[0].cpu().tolist()
    classes = checkpoint['class_names']
    result = {'prediction':classes[max(range(len(classes)), key=lambda i: probabilities[i])],
              'probabilities':dict(zip(classes, probabilities)), 'output_rule':'final fusion head',
              'notice':'Research classification output; not a clinical diagnosis.'}
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
