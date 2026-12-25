"""Compile a versioned portable add-on without changing the old product."""
from pathlib import Path
here=Path(__file__).resolve().parent;root=here.parent
old=(root/'touchlab_grip.py').read_text('utf8');maths=old[:old.index('def grasp(')]
maths=maths.replace('Grip | 实时抓握','Fit | 实时指腹贴合').replace('(2,1,0)','(2,2,0)').replace('fixed,w*q[:,0:1]))','fixed,w*q[:,0:1],w,np.flatnonzero(mask)))')
maths=maths[:maths.index('THUMB_CLOSED=')]+maths[maths.index('def opposed_xyz('):maths.index('def grip_pose(')]+maths[maths.index('def fruit_escape('):]
body=old[old.index('def arch_fit('):].replace("MARK='tl_grip_v21'","MARK='tl_fit_v22'").replace('TouchLab_Grip.blend','TouchLab_Fit.blend')
body=body.replace("        self.coarse=[]", "        setup_contact(self,o[SKIN])\n        self.coarse=[]").replace("        obj_loc,R,sc=targets[st]","        clear_contact(self,skin)\n        obj_loc,R,sc=targets[st]")
body=body.replace("for k in ('gap','softness'", "for k in ('pad_fit','peel_gap','gap','softness'")
body=body.replace("        box=l.box();box.label(text='手势输入')", """        if _live and _live.station==3:
            box.prop(r,'[\"pad_fit\"]',text='指腹贴合',slider=True)
            box.prop(r,'[\"peel_gap\"]',text='果皮间隙 mm',slider=True)
            if on:box.label(text='贴合指节   %d / 14'%_live.bands)
        box=l.box();box.label(text='手势输入')""").replace("('gap','间隙 mm')","('gap','其他工位间隙 mm')").replace("bl_label='TouchLab  /  实时抓握'","bl_label='TouchLab  /  实时贴合'")
source=maths+(here/'seat_solver.py').read_text('utf8')+'\n'+body
compile(source,'touchlab_fit.py','exec');out=root/'touchlab_fit.py'
if out.exists():assert 'Fit | 实时指腹贴合' in out.read_text('utf8')
out.write_text(source,'utf8');print('Built',out.name,len(source.encode('utf8')))
