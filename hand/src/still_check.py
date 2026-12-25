from pathlib import Path
code=Path(__file__).with_name('reel_check.py').read_text('utf8').replace("src=root/'touchlab_gray.py'","src=root/'review/touchlab_fixed.py'").replace('tl_gray_v23','tl_fixed_v24').replace('touchlab_gray','touchlab_fixed').replace('len(bpy.data.actions)==4','len(bpy.data.actions)==3').replace('(w,fruit,s.camera,s.camera.data)','(w,s.camera,s.camera.data)').replace('reel_motion.json','still_motion.json').replace('reel_checked.json','still_checked.json')
code=code[:code.index("print('carry errors'")]+'''print('bands',min(t['bands'] for t in track[:192]))
for sub in (track[:192],track[192:336]):
    for k in ('palm','loc','finger','tip','lift','hits','gaps','angles','total','support'):
        d=np.array([r[k] for r in sub]);print(k,'min',d.min(0).round(4),'max',d.max(0).round(4),'step',np.max(np.abs(np.diff(d,axis=0))).round(5))
''' +code[code.index('report={'):]
code=code.replace('    track.append(record)', '''    if f<=336:
        assert not plate.animation_data and not fruit.animation_data
        wrist=rig.evaluated_get(dg);palm=wrist.matrix_world@wrist.pose.bones[m.ROOT].head
        finger=wrist.matrix_world@wrist.pose.bones[m.bone(0,2)].tail
        angles=np.array([wrist.pose.bones[m.bone(i,j)].rotation_euler.x for i in range(4) for j in range(3)])*57.296
        ends=np.array([tuple(wrist.matrix_world@wrist.pose.bones[m.bone(i,2)].tail-palm) for i in range(5)])
        controls=list(w.rotation_euler)+[w[k] for k in ['curl','spread','grip',*m.CTRL]]+list(s.camera.location)+list(s.camera.rotation_euler)+[s.camera.data.ortho_scale]
        if f in (1,193):saved=controls
        assert saved==controls,(f,controls,saved)
        if f==1:fixed=[ob.matrix_world.copy() for ob in [fruit,plate]]
        assert all(ob.matrix_world==mat for ob,mat in zip([fruit,plate],fixed))
        support=[]
        if st==3:
            for i,part in enumerate(v.parts):
                d=m.fruit_d(skin[part[9]]-np.array(fruit.location))
                for mask in v.pad_masks[i]:support.append(int(np.count_nonzero(mask&(d<.21))))
        record.update(palm=list(palm),loc=list(w.location),finger=list(finger),angles=angles.tolist(),total=ends.tolist(),support=min(support,default=0))
    track.append(record)''')
exec(code)
