from pathlib import Path
import sys
src=Path(__file__).with_name('reel_record.py').read_text('utf8').replace('review/reel_stage.blend','review/still_stage.blend').replace('TouchLab_Gray.blend','TouchLab_Fixed.blend').replace('tl_gray_v23','tl_fixed_v24').replace('touchlab_gray','touchlab_fixed').replace("src=root/(key+'.py')","src=root/'review'/(key+'.py')").replace('range(1,721)','range(1,721 if full else 337)').replace('folder.name.startswith(\'reel_\')','folder.name.startswith(\'reel_fixed\')')
exec(src)
