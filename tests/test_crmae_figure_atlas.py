import gzip
import struct

import numpy as np
import pytest

from tools.crmae_figure_atlas import coverage, cycles, development, nifti_header, ordered_spread
from tools.crmae_atlas_ted import opposite


def test_window_union_and_visible_pair_alignment():
    assert coverage([0,16,32,48,64])==128
    assert coverage([0,0,80])==128
    starts=[0,16,32,48,64]
    order=ordered_spread(starts)
    assert order[0]==32 and set(order)==set(starts)
    assert coverage(order[:2])==96
    assert coverage(order[:3])==128
    # Odd offset may retain additional native pairs without additional real frames at the same rate.
    assert len({(j,j+1) for i in (0,1) for j in range(i,i+64,2)})==64
    assert coverage([0,1])==65


def test_proxy_cycles_only_use_complete_intervals_and_native_tubelet_spacing():
    fps=50
    x=100+30*np.cos(2*np.pi*(np.arange(90)-4)/20)
    found=cycles(x,fps,native_step=2)
    assert len(found)>=3
    assert all(0<a['start']<a['low']<a['end']<len(x)-1 for a in found)
    assert [x['duration'] for x in found]==pytest.approx([.8]*len(found),abs=.08)
    assert cycles(np.ones(60),fps)==[]


def test_development_only_and_no_label_columns_survive(tmp_path):
    (tmp_path/'FileList.csv').write_text('FileName,Split,FPS,EF\na,TRAIN,50,10\nb,VAL,44,52\nc,TEST,90,70\n')
    (tmp_path/'Videos_frame_counts.csv').write_text('filename,frame_count\na.avi,200\nb.avi,130\nc.avi,140\n')
    rows, counts=development(tmp_path)
    assert rows=={'a':{'Split':'TRAIN','FPS':'50'},'b':{'Split':'VAL','FPS':'44'}}
    assert counts=={'a':200,'b':130}


def test_nifti_inventory_reads_header_without_label_payload(tmp_path):
    h=bytearray(352)
    struct.pack_into('<i',h,0,348);struct.pack_into('<8h',h,40,3,640,480,180,1,1,1,1)
    struct.pack_into('<h',h,70,2);struct.pack_into('<8f',h,76,1,1,1,40,1,1,1,1)
    struct.pack_into('<f',h,108,352);h[344:348]=b'n+1\0';h[123]=16
    p=tmp_path/'a.nii.gz'
    with gzip.open(p,'wb') as f:f.write(h)
    with gzip.open(p,'rb') as f:
        actual=nifti_header(f)
        assert f.tell()==352
    assert actual['shape']==(640,480,180) and actual['spacing'][2]==40


def test_ted_opposite_is_equal_area_but_not_equal_direction():
    area=100+35*np.cos(np.linspace(0,2*np.pi,41))
    x=opposite(area,20,50)
    assert x['early']<20<x['late'] and x['gap_fraction']<=.05
    assert x['early_rate']<-.2 and x['late_rate']>.2
    assert opposite(np.arange(41),20,50) is None


def test_ted_grid_projection_checks_physical_geometry_and_exact_pixels():
    from tools.crmae_atlas_ted_grid_audit import packed, square_projection

    identity = (1., 0., 0., 1.)
    native_grid = ((4, 5), (.308, .154), (2., 3.), identity)
    raw = np.arange(20, dtype=np.uint8).reshape(5, 4)
    projected, target_grid = square_projection(raw, native_grid)
    assert target_grid == ((4, 3), (.308, .308), (2., 3.), identity)
    assert packed(projected, target_grid) == packed(raw[::2].astype(np.float32), target_grid)
    assert packed(projected, target_grid) != packed(projected, ((4, 3), (.308, .308), (2., 3.154), identity))


def test_ted_grid_keeps_original_score_and_margin_gates():
    from tools.crmae_atlas_ted_grid_audit import projected_score_pass

    assert projected_score_pass(.995, .005)
    assert not projected_score_pass(.99499, .10)
    assert not projected_score_pass(1., .00499)
