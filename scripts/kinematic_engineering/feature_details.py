"""Feature-level source diagnostics and fold-wise redundancy, without refitting models."""
import re

from support import RESULT, cohort, csv, groups, np, pd, workbook


def run():
    data,src=cohort(); x,y,mapping=data['X'],data['y'],data['mapping']
    out=RESULT/'E2'
    assert (out/'RUN_STATUS.json').exists()
    detail,support,redundant=[],[],[]
    for field in ('id_city','id_school_ppp'):
        codes=src[field].fillna('<missing>').to_numpy(str)
        for label in ('all',0,1):
            mask=np.ones(len(y),bool) if label=='all' else y==label
            levels,counts=np.unique(codes[mask],return_counts=True)
            levels=levels[(counts>=5)&(levels!='<missing>')]
            at=mask&np.isin(codes,levels)
            support.append(dict(source=field,label_scope=str(label),eligible_sources=len(levels),n=int(at.sum()),
                                estimable=len(levels)>=2))
            if len(levels)<2: continue
            center=x[at].mean(0); denominator=((x[at]-center)**2).sum(0)
            numerator=sum(int(g.sum())*(x[g].mean(0)-center)**2 for g in (at&(codes==level) for level in levels))
            eta=np.divide(numerator,denominator,out=np.zeros(x.shape[1]),where=denominator>0)
            detail.extend(mapping[['column','task','feature','group']].assign(source=field,label_scope=str(label),
                              eligible_sources=len(levels),participants=int(at.sum()),eta2=eta).to_dict('records'))
    for fold in range(6):
        train,_,_=groups(fold)
        z=x[train]; sd=z.std(0); z=(z-z.mean(0))/np.where(sd>0,sd,1)
        high=abs(z.T@z/len(z))>=.9
        np.fill_diagonal(high,False)
        for name,frame in mapping.groupby('group'):
            cols=frame.column.to_numpy(); others=np.setdiff1d(np.arange(x.shape[1]),cols)
            redundant.append(dict(fold=fold,group=name,features=len(cols),
                                  any_same_group=int(high[np.ix_(cols,cols)].any(axis=1).sum()),
                                  any_other_group=int(high[np.ix_(cols,others)].any(axis=1).sum())))
    parts={'Feature_source_eta':detail,'Feature_source_support':support,'Feature_redundancy':redundant}
    for key,rows in parts.items(): csv(out/f'{key}.csv',rows)
    workbook(out/'E2.xlsx',{p.stem:pd.read_csv(p) for p in sorted(out.glob('*.csv'))})
    path=out/'REPORT_VI.md'; text=path.read_text(encoding='utf8')
    text=re.split(r'\n## Kiểm tra từng đặc trưng\n',text,maxsplit=1)[0]
    text+='''
## Kiểm tra từng đặc trưng

Bảng eta² theo từng cột dùng những nguồn có ít nhất năm người trong phạm vi đang xét. Bảng support ghi cả phạm vi thiếu ít nhất hai nguồn đủ cỡ mẫu. Trong Group 0, city không có độ phủ để ước lượng liên hệ. Correlation audit tính riêng trên Train của sáu outer fold và đếm số cột có ít nhất một cột khác với |r| ≥ 0,90, trong và ngoài nhóm đặc trưng. Những đối chiếu này mô tả dữ liệu quan sát, và city/site không được dùng để lọc predictor.

[Eta² theo đặc trưng](Feature_source_eta.csv) · [Độ phủ nguồn](Feature_source_support.csv) · [Dư thừa theo fold](Feature_redundancy.csv)
'''
    path.write_text(text,encoding='utf8')


if __name__=='__main__':
    run()
