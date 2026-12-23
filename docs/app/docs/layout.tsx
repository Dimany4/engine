import { DocsLayout } from '@hanzo/docs-ui/layouts/docs';
import type { ReactNode } from 'react';
import { source } from '@/lib/source';

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <DocsLayout
      tree={source.pageTree}
      nav={{ title: 'Hanzo Engine', url: '/docs' }}
      links={[
        { text: 'Hanzo Docs', url: 'https://docs.hanzo.ai' },
        { text: 'GitHub', url: 'https://github.com/hanzoai/engine' },
      ]}
    >
      {children}
    </DocsLayout>
  );
}
