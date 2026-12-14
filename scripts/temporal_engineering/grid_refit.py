"""Isolate which Grid–Clock feature families drive refit sensitivity."""
from grid_clock import model
from study import ROOT, cohort, groups, np, paired, pd, publish
from benchmark import BLOCKS, block_matrix

NAMES={
    'Fractional':('fractional05_rms','fractional05_p90','fractional15_rms','fractional15_p90'),
    'WaveletPacket':tuple(f'band{i}' for i in range(8)),
    'Modulation':('entropy','centroid','high_band','envelope_cv','envelope_energy'),
    'SpectralEntropy':('speed_entropy','pressure_entropy','speed_centroid','pressure_centroid'),
    'Nonlinear':('ordinal_entropy','mobility','complexity','turn_fraction','relative_mad'),
    'TrajectoryEnergyFFT':('length','duration','straightness','turn_mean','speed_energy','pressure_energy',
                           'speed_high','pressure_high','speed_p90','speed_p25'),
}


def run():
    data,_=cohort()
    y,k=data['y'],data['X']
    cache={view:{block:block_matrix(view,(block,)) for block in BLOCKS} for view in ('grid','clock')}
    audit=[]
    for block,names in NAMES.items():
        a,b=(cache[mode][block].reshape(258,14,1+2*len(names)) for mode in ('grid','clock'))
        for j,name in enumerate(names):
            picked=[1+j,1+len(names)+j]
            x,z=a[:,:,picked],b[:,:,picked]
            diff=abs(x-z)/np.maximum(1,np.maximum(abs(x),abs(z)))
            audit.append(dict(block=block,feature=name,q99=float(np.quantile(diff,.99)),
                              fraction_above_point001=float(np.mean(diff>.001)),maximum=float(diff.max())))
    designs={
        'Grid':('grid',()),'Clock':('clock',()),
        'Grid + Clock ordinal and modulation':('grid',('Nonlinear','Modulation')),
        'Clock + Grid ordinal and modulation':('clock',('Nonlinear','Modulation')),
        'Grid + Clock Nonlinear':('grid',('Nonlinear',)),
        'Grid + Clock Modulation':('grid',('Modulation',)),
        'Grid rounded 10 digits':('grid',()),'Clock rounded 10 digits':('clock',()),
    }
    output={}
    for name,(mode,substitution) in designs.items():
        other='clock' if mode=='grid' else 'grid'
        signal=np.column_stack([cache[other if block in substitution else mode][block] for block in BLOCKS])
        if 'rounded' in name:
            signal=signal.round(10)
        x=np.column_stack((k,signal))
        p=np.empty(258)
        for fold in range(6):
            train,test,_=groups(fold)
            p[test]=model(train,x,y).predict_proba(x[test])[:,1]
        output[name]=p
    base=output['Grid']
    rows=[]
    for name,p in output.items():
        rows.extend(dict(model=name,decision_changes=int(((p>.5)!=(base>.5)).sum()),**r)
                    for r in paired(y,data['fold'],p,p>.5,base,base>.5))
    publish('Grid_Clock_Refit',output,dict(vs_Grid=rows,Feature_columns=audit),
            'Bổ sung đối chứng Grid–Clock giữ nguyên Kinematic. Tráo riêng block Nonlinear, Modulation hoặc cả hai '
            'giữa hai feature matrix đã có. Hai phép refit làm tròn 10 chữ số chỉ tác động block mới. '
            'Ordinal entropy dùng thứ hạng speed của ba điểm liên tiếp, có thể đổi vì sai số rất nhỏ khi speed bằng hoặc gần bằng nhau. '
            'Modulation chuẩn hóa phân bố năng lượng envelope, nên tín hiệu có envelope rất nhỏ cũng có thể đổi tỷ trọng phổ. '
            'Các can thiệp này đo tương tác giữa độ nhạy của descriptor và bước phân bin/fit cây. Đây là phân tích thăm dò từ A2 đã hoàn tất.',
            False)


if __name__=='__main__':
    run()
