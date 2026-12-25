"""Send one local file through the existing desktop Blender MCP service."""
import socket, json, sys, pathlib, textwrap
root=pathlib.Path(__file__).resolve().parents[1]
path=pathlib.Path(sys.argv[1]).resolve();assert path.parent==root/'src'
code='import bpy,traceback\ntry:\n    base='+repr(str(root))+'\n'+textwrap.indent(path.read_text('utf-8'),'    ')+'\nexcept Exception:\n    print(traceback.format_exc())'
payload=json.dumps({'type':'execute_code','params':{'code':code}}).encode()
with socket.create_connection(('127.0.0.1',9876),5) as con:
    con.settimeout(75);con.sendall(payload);response=b''
    while len(response)<4_000_000:
        b=con.recv(65536)
        if not b:break
        response+=b
        try:result=json.loads(response);break
        except (ValueError,UnicodeError):pass
    else:raise RuntimeError('Response too large')
if result['status']!='success':raise RuntimeError(result)
body=result['result']['result'];print(body);sys.exit(int('Traceback (most recent call last)' in body))
