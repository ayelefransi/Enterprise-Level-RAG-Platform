import React from 'react';
import { Menu } from 'lucide-react';
import { useAppStore } from '@/stores/appStore';

export const PageHeader: React.FC<{ title: string; subtitle?: string; actions?: React.ReactNode }> = ({ title, subtitle, actions }) => {
  const setSidebarOpen = useAppStore((s) => s.setSidebarOpen);
  return (
    <header className="page-header">
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, minWidth: 0 }}>
        <button className="mobile-menu-btn" onClick={() => setSidebarOpen(true)} aria-label="Open navigation"><Menu size={20} /></button>
        <div style={{ minWidth: 0 }}>
          <h2 className="page-header__title">{title}</h2>
          {subtitle && <p className="page-header__subtitle">{subtitle}</p>}
        </div>
      </div>
      {actions && <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>{actions}</div>}
    </header>
  );
};

export const Page: React.FC<{ title: string; subtitle?: string; actions?: React.ReactNode; children: React.ReactNode }> =
  ({ title, subtitle, actions, children }) => (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      <PageHeader title={title} subtitle={subtitle} actions={actions} />
      <div className="page-body">{children}</div>
    </div>
  );

export const Card: React.FC<{ title?: string; children: React.ReactNode; actions?: React.ReactNode; style?: React.CSSProperties }> =
  ({ title, children, actions, style }) => (
    <section className="glass-card panel" style={style}>
      {(title || actions) && (
        <div className="panel__head">
          {title && <h3 className="panel__title">{title}</h3>}
          {actions}
        </div>
      )}
      {children}
    </section>
  );

export function useAsync<T>(fn: () => Promise<T>, deps: React.DependencyList = []) {
  const [data, setData] = React.useState<T | null>(null);
  const [error, setError] = React.useState<string | null>(null);
  const [loading, setLoading] = React.useState(true);
  const reload = React.useCallback(() => {
    setLoading(true);
    fn().then((d) => { setData(d); setError(null); }).catch((e) => setError(e.message)).finally(() => setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  React.useEffect(() => { reload(); }, [reload]);
  return { data, error, loading, reload, setData };
}
