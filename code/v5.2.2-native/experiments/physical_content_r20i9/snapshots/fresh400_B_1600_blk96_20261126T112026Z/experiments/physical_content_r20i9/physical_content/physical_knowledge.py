"""Attach actual WISA law text to generation; keep weak labels out of inputs."""
import json
from pathlib import Path

import torch


class WISAPhysicalKnowledge:
    def __init__(self, annotations, revisions=None):
        records=json.loads(Path(annotations).read_text())['records']
        self.records={row['sample']:row for row in records}
        if len(self.records)!=len(records):raise ValueError('Original physical sources must have unique IDs')
        self.revisions={}
        if revisions is not None:
            for revision in json.loads(Path(revisions).read_text())['records']:
                row=self.records[revision['sample']]
                if (row['video_name']!=revision['video_name'] or
                        row['physical_annotation']['phys_law']!=revision['original_text']):
                    raise ValueError('A local law repair no longer matches its original source')
                if not revision['corrected_text'].strip():raise ValueError('Keep a complete physical explanation')
                self.revisions[revision['sample']]=revision['corrected_text']

    def attach(self,evidence,sample):
        row=self.records[sample['id']]
        if sample['row']['video_name']!=row['video_name']:
            raise ValueError('Physical knowledge and the actual video cache refer to different sources')
        text=self.revisions.get(row['sample'],row['physical_annotation']['phys_law'])
        result=dict(evidence,phys_law=text,physical_knowledge_source=dict(
            dataset='WISA-80K',sample=row['sample'],video_name=row['video_name'],
            original_scope='source_video',clip_pts_seconds=row['clip_pts_seconds'],
            text_locally_revised=row['sample'] in self.revisions))
        # Annotation targets are deliberately returned separately. They do
        # not become Qwen text, physical memory values or generation inputs.
        return (result,torch.tensor([row['qualitative_targets_17']],device=sample['latent'].device),
            torch.tensor([row['qualitative_available_17']],device=sample['latent'].device,dtype=torch.bool))
