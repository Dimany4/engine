import type { MDXComponents } from 'mdx/types';
import defaultComponents from '@hanzo/docs-ui/mdx';
import { Throughput } from '@/components/Throughput';

export function useMDXComponents(components: MDXComponents): MDXComponents {
  return { ...defaultComponents, Throughput, ...components };
}
