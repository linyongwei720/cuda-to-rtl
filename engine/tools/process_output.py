"""Capture UTF-8 tools and Windows WSL UTF-16 diagnostics without locale readers."""
import codecs,subprocess

def decode_output(data):
    if data is None:return ''
    if isinstance(data,str):return data
    if data.startswith((codecs.BOM_UTF16_LE,codecs.BOM_UTF16_BE)):return data.decode('utf-16',errors='replace')
    if len(data)>=8 and len(data)%2==0:
        if data[1::2].count(0)>=len(data)//4:return data.decode('utf-16-le',errors='replace')
        if data[0::2].count(0)>=len(data)//4:return data.decode('utf-16-be',errors='replace')
    return data.decode('utf-8-sig',errors='replace')

def run_text(*args,**kwargs):
    """Return decoded captured output and preserve the actual exit status."""
    for key in ('text','universal_newlines','encoding','errors'):kwargs.pop(key,None)
    check=kwargs.pop('check',False)
    if isinstance(kwargs.get('input'),str):kwargs['input']=kwargs['input'].encode('utf-8')
    result=subprocess.run(*args,**kwargs)
    result.stdout=decode_output(result.stdout);result.stderr=decode_output(result.stderr)
    if check and result.returncode:raise subprocess.CalledProcessError(result.returncode,result.args,result.stdout,result.stderr)
    return result
