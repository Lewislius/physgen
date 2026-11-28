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
    command = ['bash', '-c', 'source "$1"; shift; exec "$@"', 'deepseek-advisory',
               str(HERE/'deepseek_env.sh'), '/home/liuzhirui/.local/bin/claude',
               '--bare', '--tools', '', '--disable-slash-commands',
               '--system-prompt', 'You are an active video-generation research collaborator. '
               'Propose concrete architectures and modules, critically revise your partner proposals, '
               'and continue the same shared design conversation. Provide conclusions, formulas, '
               'counterexamples and decisions. Do not use tools or claim unmeasured results.', '--effort', 'max',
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
                                   env=env, cwd=HERE, timeout=600)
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
