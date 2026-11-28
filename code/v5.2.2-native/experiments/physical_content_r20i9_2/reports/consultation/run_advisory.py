"""Run a tools-disabled Claude/DeepSeek design turn with an in-memory credential."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--input', type=Path, nargs='+', required=True)
    session = parser.add_mutually_exclusive_group()
    session.add_argument('--session-id')
    session.add_argument('--resume')
    args = parser.parse_args()
    if not args.name.replace('_', '').isalnum():
        raise ValueError('Use a simple local turn name')
    credential = os.environ['ANTHROPIC_AUTH_TOKEN']
    env = os.environ.copy()
    env.update(ANTHROPIC_API_KEY=credential, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1')
    for key in ('CLAUDE_CODE_OAUTH_TOKEN', 'ANTHROPIC_CUSTOM_HEADERS'):
        env.pop(key, None)
    prompt = '\n\n'.join(f'===== {path.name} =====\n{path.read_text()}' for path in args.input)
    (HERE/f'{args.name}_conversation.zh.txt').write_text(prompt+'\n')
    result_path = HERE/f'{args.name}_result.zh.txt'
    status_path = HERE/f'{args.name}_status.json'
    if result_path.exists():
        raise FileExistsError('Do not overwrite a completed consultation turn')
    status = dict(status='running', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  requested_model='deepseek-flash[1m]', transport='claude_bare',
                  tools_enabled=False, credentials_persisted=False, input_characters=len(prompt))
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2)+'\n')
    command = ['bash', '-c', 'set -e; source "$1"; shift; exec "$@"', 'deepseek-advisory',
               str(HERE/'deepseek_env.sh'), '/home/liuzhirui/.local/bin/claude',
               '--bare', '--tools', '', '--disable-slash-commands',
               '--system-prompt', '你是视频生成研究合作伙伴。双方都提出具体设计，批判并改进同一方案。'
               '统一用常见翻译和常用中文，直接说明读了什么、如何处理、影响生成哪一步、解决什么问题。'
               '不用凸包、张成内、源关系、算子等生硬或含糊的词，也不临时造名词；'
               '涉及公式先用人话解释，reasoning可称物理说明，注意力必须说明在选择哪些内容。'
               '按物理模块、物理增强模块、物理融合模块、语义融合模块等功能命名，'
               '不要使用xx算子或xx网络模块。给出计算流程、学习方法、反例及实质修改，'
               '不要只做风险检查，不使用工具，不编造评测，不把未验证问题说成已经解决。', '--effort', 'max',
               '--model', 'deepseek-flash[1m]', '--output-format', 'json', '-p']
    if args.session_id:
        command += ['--session-id', args.session_id]
    elif args.resume:
        command += ['--resume', args.resume]
    else:
        command += ['--no-session-persistence']
    print(f'DeepSeek design turn {args.name} started.', flush=True)
    try:
        completed = subprocess.run(command, input=prompt, capture_output=True, text=True,
                                   env=env,
                                   cwd=HERE.parents[2]/'physical_content_r20i9/reports/consultation',
                                   timeout=600)
        stdout = completed.stdout.replace(credential, '<redacted>')
        try:
            response = json.loads(stdout)
        except json.JSONDecodeError:
            response = dict(is_error=True, result=stdout)
        answer = response.get('result', '')
        result_path.write_text(answer+'\n')
        status.update(status='complete' if completed.returncode == 0 and not response.get('is_error') else 'failed',
                      ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      returncode=completed.returncode, duration_ms=response.get('duration_ms'),
                      stop_reason=response.get('stop_reason'), session_id=response.get('session_id'),
                      usage=response.get('usage'),
                      stderr=completed.stderr.replace(credential, '<redacted>')[-1200:])
    except subprocess.TimeoutExpired:
        status.update(status='timeout_600s', ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        answer = 'No completed advice returned; no proposal accepted.'
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({key: status.get(key) for key in ('status', 'duration_ms', 'stop_reason')}, ensure_ascii=False), flush=True)
    print(answer[:2800], flush=True)


if __name__ == '__main__':
    main()
