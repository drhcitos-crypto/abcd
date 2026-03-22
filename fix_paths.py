from pathlib import Path
import re

labels_dir = Path('labels')
fixed = 0

for f in labels_dir.glob('*_labels.json'):
    text = f.read_text(encoding='utf-8')
    # 把 "F:\3 这种单斜杠替换成双斜杠，只处理 F:\ 开头的路径
    # 用正则匹配 JSON 字符串里的路径
    new_text = re.sub(r'"F:\\([^\\])', r'"F:\\\\' + r'\1', text)
    if new_text != text:
        f.write_text(new_text, encoding='utf-8')
        print(f'修复: {f.name}')
        fixed += 1
    else:
        print(f'无需修复: {f.name}')

print(f'\n完成，共修复 {fixed} 个文件')
