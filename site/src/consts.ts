export const SITE = {
  title: 'OpenSecond Cognition',
  shortTitle: 'OpenSecond Cognition',
  arabicTitle: 'OpenSecond Cognition',
  description:
    'Modular research-grade Rust building blocks — built stone upon stone for a human to read, study, and compose.',
  author: 'aboudzein',
  github: 'https://github.com/opensecond/cognition',
  blog: 'https://aboudzein.github.io',
  basePath: '',
};

export function withBase(path: string): string {
  const clean = path.startsWith('/') ? path : `/${path}`;
  return `${SITE.basePath}${clean}`;
}
