"""Tamara: multi-person online-class video dataset preparation.

This produces OBSERVED HEAD-DIRECTION annotations, not mental attention labels.
All automatically generated labels are Unknown/PENDING until a human reviews them.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT/'data'/'videos'
CROPS = ROOT/'data'/'crops'
PREVIEWS = ROOT/'data'/'previews'
PROCESSED = ROOT/'data'/'processed'
ANN = ROOT/'data'/'annotations'/'direction_labels.csv'
REPORTS = ROOT/'results'
LAYOUTS = ROOT/'config'/'layouts_tamara.json'
DIRECTIONS = ['Forward','Left','Right','Down','Up','Unknown']
FRAME_COLUMNS = ['video_name','participant_id','tile_id','frame_number','timestamp_seconds','crop_path','face_detected','blur_score','brightness','quality_flag','review_required']
LABEL_COLUMNS = ['video_name','participant_id','tile_id','frame_number','timestamp_seconds','head_direction','label_origin','review_status','review_note']


def init():
    for p in (VIDEOS, CROPS, PREVIEWS, PROCESSED, ANN.parent, REPORTS):p.mkdir(parents=True,exist_ok=True)


def read_layouts():
    return json.loads(LAYOUTS.read_text(encoding='utf-8'))


def layout(name):
    layouts=read_layouts()
    if name not in layouts:raise ValueError(f'No layout for {name}; edit {LAYOUTS}')
    return layouts[name]


def tiles(lay):
    b=lay['gallery_bounds']; rows=lay['rows']; cols=lay['cols']; omit=set(lay.get('omit',[])); rects={}
    for r in range(rows):
        for c in range(cols):
            tag=f'r{r+1}c{c+1}'
            if tag in omit:continue
            rects[tag]=[b[0]+(b[2]-b[0])*c/cols,b[1]+(b[3]-b[1])*r/rows,b[0]+(b[2]-b[0])*(c+1)/cols,b[1]+(b[3]-b[1])*(r+1)/rows]
    rects.update(lay.get('extra_tiles',{}))
    if 'include_tiles' in lay:rects={k:v for k,v in rects.items() if k in lay['include_tiles']}
    return rects


def clip_box(b,w,h):
    return max(0,round(b[0]*w)),max(0,round(b[1]*h)),min(w,round(b[2]*w)),min(h,round(b[3]*h))


def get_video(name):
    path=VIDEOS/name
    if not path.is_file():raise FileNotFoundError(f'Missing video: {path}')
    return path


def properties(path):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():return {'video_name':path.name,'readable':False}
    fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w=int(cap.get(3));h=int(cap.get(4));cap.release()
    return dict(video_name=path.name,readable=True,fps=round(float(fps),4),source_frames=n,duration_seconds=round(n/fps,3) if fps else 0,width=w,height=h,configured_tiles=len(tiles(layout(path.name))))


def inspect():
    init();rows=[]
    for path in sorted(VIDEOS.glob('*.mp4')):
        item=properties(path);rows.append(item)
        print(f"{path.name}: {item.get('duration_seconds','?')}s, {item.get('width','?')}x{item.get('height','?')}, tiles={item.get('configured_tiles','?')}")
    if not rows: print('No MP4 files found in',VIDEOS);return
    pd.DataFrame(rows).to_csv(PROCESSED/'video_inventory.csv',index=False)
    print('Saved:',PROCESSED/'video_inventory.csv')


def preview(name,seconds):
    init();lay=layout(name);cap=cv2.VideoCapture(str(get_video(name)))
    if not cap.isOpened():raise RuntimeError('Cannot open '+name)
    for sec in seconds:
        cap.set(cv2.CAP_PROP_POS_MSEC,1000*sec);ok,im=cap.read()
        if not ok:continue
        h,w=im.shape[:2];im=im.copy()
        for key,b in tiles(lay).items():
            x0,y0,x1,y1=clip_box(b,w,h)
            cv2.rectangle(im,(x0,y0),(x1,y1),(0,255,255),2)
            cv2.putText(im,key,(x0+5,max(18,y0+22)),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
        target=PREVIEWS/f'{Path(name).stem}_at_{sec:g}s.jpg'
        cv2.imwrite(str(target),im)
        print('Saved:',target)
    cap.release()


def face_detector():
    if not hasattr(cv2,'CascadeClassifier'):
        raise RuntimeError('Your OpenCV installation lacks CascadeClassifier. Run: py -V:3.11 -m pip install --force-reinstall opencv-python==4.11.0.86')
    detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    if detector.empty():raise RuntimeError('Unable to load OpenCV frontal face cascade')
    return detector


def quality(im,det):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    # Detect on a smaller image: much faster for 1080p Zoom galleries.
    small=cv2.resize(gray,(min(240,gray.shape[1]),max(1,round(gray.shape[0]*min(240,gray.shape[1])/gray.shape[1])))) if gray.shape[1]>240 else gray
    blur=float(cv2.Laplacian(gray,cv2.CV_64F).var())
    light=float(gray.mean())
    # Detection is a rough quality indicator, not a proof of face absence.
    detections=det.detectMultiScale(small,scaleFactor=1.2,minNeighbors=3,minSize=(22,22))
    face=len(detections)>0
    flag='review' if (not face or blur<35 or light<35 or light>225) else 'ok'
    return face,round(blur,2),round(light,2),flag


def save_csv(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False)


def read_csv_or_empty(path,columns):
    if path.exists() and path.stat().st_size>0:return pd.read_csv(path,keep_default_na=False)
    return pd.DataFrame(columns=columns)


def extract(name=None,sample_fps=1.0,limit_seconds=None,overwrite=False):
    init()
    if sample_fps<=0:raise ValueError('--fps must be positive')
    names=[name] if name else sorted(p.name for p in VIDEOS.glob('*.mp4'))
    if not names:raise RuntimeError('No MP4 files found')
    detector=face_detector()
    old=read_csv_or_empty(PROCESSED/'crop_index.csv',FRAME_COLUMNS)
    all_new=[]
    for video in names:
        source=get_video(video);cap=cv2.VideoCapture(str(source));src_fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if src_fps<=0 or n<=0:print('Skipping unreadable:',video);continue
        duration=n/src_fps
        if limit_seconds is not None:duration=min(duration,limit_seconds)
        count=0
        for i in range(math.ceil(duration*sample_fps)):
            frame_id=min(n-1,int(round(i*src_fps/sample_fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id); ok,frame=cap.read()
            if not ok:continue
            h,w=frame.shape[:2]
            for tile,b in tiles(layout(video)).items():
                x0,y0,x1,y1=clip_box(b,w,h)
                crop=frame[y0:y1,x0:x1]
                if crop.size==0:continue
                pid=f'{Path(video).stem}__{tile}'
                rel=Path('data')/'crops'/Path(video).stem/tile/f'{frame_id:07d}.jpg'
                target=ROOT/rel;target.parent.mkdir(parents=True,exist_ok=True)
                if overwrite or not target.exists():cv2.imwrite(str(target),crop,[int(cv2.IMWRITE_JPEG_QUALITY),86])
                face,blur,bright,flag=quality(crop,detector)
                all_new.append(dict(video_name=video,participant_id=pid,tile_id=tile,frame_number=frame_id,timestamp_seconds=round(frame_id/src_fps,4),crop_path=rel.as_posix(),face_detected=face,blur_score=blur,brightness=bright,quality_flag=flag,review_required=True))
                count+=1
        cap.release();print(f'{video}: {count} participant-frame crops sampled')
    if not all_new:raise RuntimeError('No participant frames extracted')
    new=pd.DataFrame(all_new,columns=FRAME_COLUMNS)
    index=pd.concat([old[FRAME_COLUMNS],new],ignore_index=True)
    keys=['video_name','participant_id','frame_number']
    index=index.drop_duplicates(keys,keep='last').sort_values(['video_name','participant_id','timestamp_seconds'])
    save_csv(index,PROCESSED/'crop_index.csv')
    # Safe automatic annotations: no guessed orientation from faces.
    existing=read_csv_or_empty(ANN,LABEL_COLUMNS)
    automatic=index[['video_name','participant_id','tile_id','frame_number','timestamp_seconds']].copy()
    automatic['head_direction']='Unknown'
    automatic['label_origin']='automatic_placeholder'
    automatic['review_status']='PENDING'
    automatic['review_note']='No reliable direction label until checked by human'
    all_labels=pd.concat([automatic,existing],ignore_index=True).drop_duplicates(keys,keep='last')
    save_csv(all_labels[LABEL_COLUMNS].sort_values(keys),ANN)
    print(f'Indexed {len(index)} crops; {len(all_labels)} annotation rows (unreviewed rows set to Unknown).')
    print('Next: python src/dataset_tamara.py review --video online_004.mp4 --participant r1c2')


def review(video=None,participant=None,only_pending=True):
    init();index=read_csv_or_empty(PROCESSED/'crop_index.csv',FRAME_COLUMNS)
    if index.empty:raise RuntimeError('Extract first')
    labels=read_csv_or_empty(ANN,LABEL_COLUMNS)
    if labels.empty:raise RuntimeError('No annotations found; extract first')
    data=index.merge(labels,on=['video_name','participant_id','tile_id','frame_number','timestamp_seconds'],how='left',validate='one_to_one')
    if video:data=data[data.video_name==video]
    if participant:
        p=participant if '__' in participant else f'{Path(video).stem}__{participant}' if video else participant
        data=data[data.participant_id==p]
    if only_pending:data=data[data.review_status!='REVIEWED']
    data=data.sort_values(['video_name','participant_id','timestamp_seconds'])
    if data.empty:print('No frames needing review for this selection');return
    dictionary={ord('1'):'Forward',ord('2'):'Left',ord('3'):'Right',ord('4'):'Down',ord('5'):'Up',ord('6'):'Unknown',ord('f'):'Forward',ord('l'):'Left',ord('r'):'Right',ord('d'):'Down',ord('a'):'Up',ord('x'):'Unknown'}
    keys=['video_name','participant_id','frame_number']
    labels=labels.set_index(keys,drop=False)
    reviewed=0;skipped=0
    try:
        for r in data.itertuples(index=False):
            crop=cv2.imread(str(ROOT/r.crop_path))
            if crop is None:continue
            max_w=850; scale=min(2.0,max_w/crop.shape[1]); im=cv2.resize(crop,(max(200,int(crop.shape[1]*scale)),max(130,int(crop.shape[0]*scale))))
            im_h,im_w=im.shape[:2]; foot=np.zeros((150,im_w,3),dtype=np.uint8)
            lines=[f'{r.participant_id} | t={r.timestamp_seconds:.2f}s | frame={r.frame_number}',
                   '1/F Forward  2/L Left  3/R Right',
                   '4/D Down  5/A Up     6/X Unknown',
                   'S skip   Q save & quit',
                   f'Existing suggestion: {r.head_direction} ({r.review_status})']
            for i,line in enumerate(lines):cv2.putText(foot,line,(7,21+i*28),cv2.FONT_HERSHEY_SIMPLEX,.47,(235,235,235),1,cv2.LINE_AA)
            cv2.imshow('Tamara | label one participant | Q to save',np.vstack([im,foot]))
            key=cv2.waitKey(0)&255
            if key in (ord('q'),ord('Q'),27):break
            key=ord(chr(key).lower()) if key<128 else -1
            if key==ord('s'):skipped+=1;continue
            if key not in dictionary:print('Unrecognized key, image not labeled');continue
            direction=dictionary[key]
            idx=(r.video_name,r.participant_id,int(r.frame_number))
            labels.at[idx,'head_direction']=direction
            labels.at[idx,'label_origin']='human_review'
            labels.at[idx,'review_status']='REVIEWED'
            labels.at[idx,'review_note']='Manually inspected face tile; head orientation only'
            reviewed+=1
            if reviewed%25==0:print(f'Human-reviewed this session: {reviewed}')
    finally:
        cv2.destroyAllWindows()
        save_csv(labels.reset_index(drop=True)[LABEL_COLUMNS],ANN)
        print('Saved',reviewed,'reviewed labels;',skipped,'skipped. CSV:',ANN)


def summary():
    init();import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    idx=read_csv_or_empty(PROCESSED/'crop_index.csv',FRAME_COLUMNS)
    ann=read_csv_or_empty(ANN,LABEL_COLUMNS)
    if idx.empty:raise RuntimeError('Extract first')
    verified=ann[ann.review_status=='REVIEWED'] if not ann.empty else ann
    counts=verified.head_direction.value_counts().reindex(DIRECTIONS,fill_value=0)
    save_csv(counts.rename_axis('head_direction').reset_index(name='reviewed_frames'),REPORTS/'direction_distribution.csv')
    vid=idx.groupby('video_name').agg(crops=('frame_number','size'),unique_tile_positions=('participant_id','nunique'),face_detected=('face_detected',lambda s:int(s.astype(str).str.lower().eq('true').sum())),quality_review=('quality_flag',lambda s:int((s=='review').sum()))).reset_index()
    reviewed_by_video=verified.groupby('video_name').size().rename('human_reviewed').reset_index() if not verified.empty else pd.DataFrame(columns=['video_name','human_reviewed'])
    vid=vid.merge(reviewed_by_video,on='video_name',how='left').fillna({'human_reviewed':0});vid['human_reviewed']=vid['human_reviewed'].astype(int)
    save_csv(vid,REPORTS/'per_video_statistics.csv')
    overview=pd.DataFrame([{'videos':idx.video_name.nunique(),'unique_video_tile_ids':idx.participant_id.nunique(),'extracted_crops':len(idx),'face_detected_crops':int(idx.face_detected.astype(str).str.lower().eq('true').sum()),'quality_flagged_crops':int((idx.quality_flag=='review').sum()),'human_reviewed_crops':len(verified),'pending_review_crops':len(ann)-len(verified),'reviewed_known_directions':int((verified.head_direction!='Unknown').sum())}])
    save_csv(overview,REPORTS/'dataset_statistics.csv')
    fig,ax=plt.subplots(figsize=(8,4));bars=ax.bar(counts.index,counts.values)
    ax.set_ylabel('Human-reviewed participant-frames');ax.set_title('Observed head directions (manual labels only)')
    ax.tick_params(axis='x',rotation=25)
    for rect in bars:ax.text(rect.get_x()+rect.get_width()/2,rect.get_height(),str(int(rect.get_height())),ha='center',va='bottom')
    fig.tight_layout();fig.savefig(REPORTS/'direction_distribution.png',dpi=150);plt.close(fig)
    print(overview.to_string(index=False));print('Saved reports to',REPORTS)


def merge_features(path,output=None):
    init();features=pd.read_csv(path);ann=pd.read_csv(ANN)
    keys=['video_name','participant_id','frame_number']
    for name,df in (('features',features),('annotations',ann)):
        missing=set(keys)-set(df.columns)
        if missing:raise ValueError(f'{name} missing {sorted(missing)}. Cannot safely merge multiple people using only timestamp.')
        if df.duplicated(keys).any():raise ValueError(f'{name} contains duplicate keys {keys}')
    target=Path(output) if output else PROCESSED/'merged_features.csv'
    target.parent.mkdir(parents=True,exist_ok=True)
    out=ann.merge(features,on=keys,how='left',validate='one_to_one',indicator=True,suffixes=('','_feature'))
    save_csv(out,target)
    print('Feature match status:',out['_merge'].value_counts().to_dict());print('Saved:',target)
    print('For supervised training, use only REVIEWED rows with known head_direction and appropriate train/test video separation.')



def export_clip(name,tile_id,limit_seconds=None):
    """Export a single gallery tile as an MP4 at source FPS for gaze/head-pose scripts.

    This is fixed-tile cropping, not biometric tracking. Verify tile stability first.
    """
    init();box=tiles(layout(name)).get(tile_id)
    if box is None:raise ValueError(f'No configured tile {tile_id} in {name}')
    cap=cv2.VideoCapture(str(get_video(name)))
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0:raise RuntimeError('Invalid source fps')
    ok,frame=cap.read()
    if not ok:raise RuntimeError('Video not readable')
    h,w=frame.shape[:2];x0,y0,x1,y1=clip_box(box,w,h)
    size=(x1-x0,y1-y0)
    target=PROCESSED/'participant_clips'/f'{Path(name).stem}__{tile_id}.mp4'
    target.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*'mp4v'),fps,size)
    if not writer.isOpened():raise RuntimeError('VideoWriter failed')
    max_frames=int(limit_seconds*fps) if limit_seconds is not None else math.inf
    count=0
    try:
        while ok and count<max_frames:
            writer.write(frame[y0:y1,x0:x1]);count+=1
            ok,frame=cap.read()
    finally:writer.release();cap.release()
    print('Exported',count,'frames to',target)
    print('WARNING: verify the same person stays in this tile throughout the interval.')


def import_pose(csv_path,video,participant,tolerance=0.6):
    """Join a single-person Raphael head-pose CSV via nearest timestamps.

    The pose CSV must be from the corresponding fixed-tile clip. It is not safe
    to join head-pose rows from an entire gallery to multiple participants.
    """
    init()
    pid=participant if '__' in participant else f'{Path(video).stem}__{participant}'
    pose=pd.read_csv(csv_path)
    if 'timestamp_seconds' not in pose.columns:raise ValueError('Pose CSV needs timestamp_seconds')
    if pose.timestamp_seconds.duplicated().any():raise ValueError('Pose CSV contains duplicate timestamps')
    ann=pd.read_csv(ANN)
    subset=ann[(ann.video_name==video)&(ann.participant_id==pid)].copy()
    if subset.empty:raise ValueError('No annotations found for '+pid)
    # Strip source-video identifiers: the cropped video has its own file name.
    pose=pose.drop(columns=[c for c in ('video_name','participant_id','tile_id','frame_number') if c in pose.columns])
    pose=pose.rename(columns={'timestamp_seconds':'pose_timestamp_seconds'})
    subset.timestamp_seconds=pd.to_numeric(subset.timestamp_seconds)
    pose.pose_timestamp_seconds=pd.to_numeric(pose.pose_timestamp_seconds)
    joined=pd.merge_asof(subset.sort_values('timestamp_seconds'),pose.sort_values('pose_timestamp_seconds'),left_on='timestamp_seconds',right_on='pose_timestamp_seconds',direction='nearest',tolerance=tolerance)
    out=PROCESSED/f'{pid}_raphael_join.csv'
    save_csv(joined,out)
    print('Saved:',out,'matched:',int(joined.pose_timestamp_seconds.notna().sum()),'of',len(joined))
    print('Use only reviewed, known-direction rows as supervised labels.')

def validate():
    idx=read_csv_or_empty(PROCESSED/'crop_index.csv',FRAME_COLUMNS)
    ann=read_csv_or_empty(ANN,LABEL_COLUMNS)
    if idx.empty:print('No crops yet');return
    keys=['video_name','participant_id','frame_number']
    print('Crops:',len(idx),'duplicates:',idx.duplicated(keys).sum())
    print('Annotations:',len(ann),'duplicates:',ann.duplicated(keys).sum())
    print('Unreviewed labels:',int((ann.review_status!='REVIEWED').sum()))
    print('Missing crop files:',sum(not (ROOT/p).is_file() for p in idx.crop_path))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('inspect');sub.add_parser('summary');sub.add_parser('validate')
    a=sub.add_parser('preview');a.add_argument('--video',required=True);a.add_argument('--seconds',nargs='+',type=float,default=[2,55,110])
    a=sub.add_parser('extract');a.add_argument('--video');a.add_argument('--fps',type=float,default=1);a.add_argument('--limit-seconds',type=float);a.add_argument('--overwrite',action='store_true')
    a=sub.add_parser('review');a.add_argument('--video');a.add_argument('--participant');a.add_argument('--all',action='store_true',help='Show reviewed frames too')
    a=sub.add_parser('merge');a.add_argument('--features',required=True);a.add_argument('--output')
    a=sub.add_parser('export-clip');a.add_argument('--video',required=True);a.add_argument('--participant',required=True);a.add_argument('--limit-seconds',type=float)
    a=sub.add_parser('import-pose');a.add_argument('--csv',required=True);a.add_argument('--video',required=True);a.add_argument('--participant',required=True);a.add_argument('--tolerance',type=float,default=0.6)
    args=p.parse_args()
    if args.command=='inspect':inspect()
    elif args.command=='preview':preview(args.video,args.seconds)
    elif args.command=='extract':extract(args.video,args.fps,args.limit_seconds,args.overwrite)
    elif args.command=='review':review(args.video,args.participant,not args.all)
    elif args.command=='summary':summary()
    elif args.command=='merge':merge_features(args.features,args.output)
    elif args.command=='validate':validate()
    elif args.command=='export-clip':export_clip(args.video,args.participant,args.limit_seconds)
    elif args.command=='import-pose':import_pose(args.csv,args.video,args.participant,args.tolerance)

if __name__=='__main__':main()
