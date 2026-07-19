import os
import json
import torch
from PIL import Image
from torch.utils.data import Dataset
import pickle
import numpy as np

class BaseDataset(Dataset):
    def __init__(self, args, tokenizer, split, transform=None):
        self.image_dir = args.image_dir
        self.ann_path = args.ann_path
        self.max_seq_length = args.max_seq_length
        self.max_MeSH_length = args.max_MeSH_length
        self.split = split
        self.tokenizer = tokenizer
        self.transform = transform
        self.ann = json.loads(open(self.ann_path, 'r').read())

        self.examples = self.ann[self.split]
        with open(args.label_path, 'rb') as f:
            self.labels = pickle.load(f)
        for i in range(len(self.examples)):
            self.examples[i]['ids'] = tokenizer(self.examples[i]['report'])[:self.max_seq_length]
            self.examples[i]['mask'] = [1] * len(self.examples[i]['ids'])
            mesh_text = ' '.join(self.examples[i]['Tags'])
            self.examples[i]['mesh_ids'] = tokenizer(mesh_text)[:self.max_MeSH_length]
            

    def __len__(self):
        return len(self.examples)


class IuxrayMultiImageDataset(BaseDataset):
    def __getitem__(self, idx):
        example = self.examples[idx]
        image_id = example['id']
        image_path = example['image_path']
        image_1 = Image.open(os.path.join(self.image_dir, image_path[0])).convert('RGB')
        image_2 = Image.open(os.path.join(self.image_dir, image_path[1])).convert('RGB')
        array = image_id.split('-')
        modified_id = array[0]+'-'+array[1]
        label = torch.FloatTensor(self.labels[modified_id])
        if self.transform is not None:
            image_1 = self.transform(image_1)
            image_2 = self.transform(image_2)
        image = torch.stack((image_1, image_2), 0)
        report_ids = example['ids']
        report_masks = example['mask']
        report_MeSH = example['mesh_ids']
        
        seq_length = len(report_ids)
        MeSH_length = len(report_MeSH)
        
        sample = (image_id, image, report_ids, report_masks, seq_length, report_MeSH, MeSH_length,label)
        return sample


class MimiccxrSingleImageDataset(BaseDataset):
    def __getitem__(self, idx):
        example = self.examples[idx]
        image_id = example['id']
        #print(image_id)
        image_path = example['image_path']
        #print(image_path[0])
        image = Image.open(os.path.join(self.image_dir, image_path[0])).convert('RGB')
        image_id = os.path.join(self.image_dir, image_path[0])
        #label_o = example['MeSH']
        label = torch.FloatTensor(self.labels[example['id']])
        #label = torch.FloatTensor([float(x) if x != '' else 0.0 for x in label_o])
        #print(label)
        if self.transform is not None:
            image = self.transform(image)
        report_ids = example['ids']
        report_masks = example['mask']
        
        report_MeSH = example['mesh_ids']
        
        seq_length = len(report_ids)
        MeSH_length = len(report_MeSH)
        sample = (image_id, image, report_ids, report_masks, seq_length, report_MeSH, MeSH_length,label)
        return sample
