import { useState } from 'react';
import { tr } from '../lib/i18n';
import { sizeGb } from '../lib/format';
import { nativeAction, type NativeJob, type NativeState } from '../lib/native';
import { go } from '../lib/store';
import { Btn, ErrorNotice, Icon } from './ui';

type InstalledModel = NonNullable<NativeState['installed']>['models'][number];

function formatContext(tokens?: number): string {
  if (!tokens || tokens <= 0) return '';
  if (tokens >= 1048576 && tokens % 1048576 === 0) return `${tokens / 1048576}M ctx`;
  if (tokens >= 1024) return `${Math.round(tokens / 1024)}K ctx`;
  return `${tokens} ctx`;
}

export function NativeQuickDeck({
  native,
  selectedId,
  busy,
  onSelectModel,
  onOpenOptions,
  onImport,
  onJobStarted,
}: {
  native: NativeState | null;
  selectedId?: string;
  busy: boolean;
  onSelectModel: (modelId: string) => void;
  onOpenOptions: (modelId: string) => void;
  onImport: () => void;
  onJobStarted: (jobId: string) => void;
}) {
  const [acting, setActing] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);

  const readyModels = (native?.installed?.models ?? []).filter(m => !m.retired && m.ready);
  if (!readyModels.length) return null;

  const instances = native?.instances ?? [];
  const runningAny = instances.some(i => i.status === 'ready');
  const apiUrl = typeof window !== 'undefined' && window.location?.origin?.startsWith('http')
    ? `${window.location.origin}/v1`
    : 'http://127.0.0.1:8791/v1';

  const instanceOf = (m: InstalledModel) =>
    instances.find(i => i.model === m.model && i.status !== 'error');

  const ordered = [...readyModels].sort((a, b) => {
    const rank = (m: InstalledModel) => {
      const inst = instanceOf(m);
      if (inst?.status === 'ready') return 0;
      if (inst?.status === 'loading') return 1;
      return 2;
    };
    return rank(a) - rank(b);
  });

  async function quickLoad(m: InstalledModel) {
    setError('');
    setActing(m.model);
    onSelectModel(m.model);
    try {
      const job = await nativeAction<NativeJob>('operations', {
        kind: 'load',
        args: { model: m.model },
      });
      if (job?.id) onJobStarted(job.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setActing(null);
    }
  }

  async function quickUnload(instanceId: string, modelId: string) {
    setError('');
    setActing(modelId);
    try {
      await nativeAction(`instances/${instanceId}/unload`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setActing(null);
    }
  }

  async function copyApiUrl() {
    try {
      await navigator.clipboard.writeText(apiUrl);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setError(`API URL: ${apiUrl}`);
    }
  }

  return (
    <section className="st-card native-quick" aria-label={tr('On this computer')}>
      <div className="native-quick__head">
        <div className="native-quick__title">
          <h2 className="h4">{tr('On this computer')}</h2>
          <button
            type="button"
            className="native-quick__api"
            title={tr('Copy API URL')}
            onClick={() => void copyApiUrl()}
          >
            <Icon name={copied ? 'check' : 'copy'} size={13} />
            <code>{apiUrl}</code>
            <span>{tr(copied ? 'Copied' : 'API')}</span>
          </button>
        </div>
        <div className="native-quick__tools">
          {runningAny ? (
            <>
              <Btn size="sm" variant="secondary" icon="chat" onClick={() => go('chat')}>
                {tr('Chat')}
              </Btn>
              <Btn size="sm" variant="ghost" icon="activity" onClick={() => go('monitor')}>
                {tr('Monitor')}
              </Btn>
            </>
          ) : null}
          <Btn size="sm" variant="ghost" icon="folder-plus" disabled={busy} onClick={onImport}>
            {tr('Other local models…')}
          </Btn>
        </div>
      </div>

      <div className="native-quick__list" role="list">
        {ordered.map(m => {
          const inst = instanceOf(m);
          const isReady = inst?.status === 'ready';
          const isLoading = inst?.status === 'loading' || acting === m.model;
          const isSelected = selectedId === m.model;
          const title = m.display_name || m.model_name || m.model;
          const meta = [
            formatContext(m.context),
            m.diskGb ? sizeGb(m.diskGb) : '',
            inst?.gpus?.length ? inst.gpus.map(g => `GPU ${g + 1}`).join(' + ') : '',
          ].filter(Boolean).join(' · ');

          return (
            <div
              key={m.model}
              role="listitem"
              className="native-quick__row"
              data-running={isReady || undefined}
              data-selected={isSelected || undefined}
            >
              <button
                type="button"
                className="native-quick__info"
                onClick={() => onSelectModel(m.model)}
              >
                <span className="native-manage-title">
                  <strong>{title}</strong>
                  {isReady ? (
                    <span className="version-tag version-tag--have">{tr('Running')}</span>
                  ) : isLoading ? (
                    <span className="version-tag">{tr('Loading')}</span>
                  ) : m.custom ? (
                    <span className="version-tag version-tag--custom">{tr('Custom')}</span>
                  ) : null}
                </span>
                {meta ? <small>{meta}</small> : null}
              </button>
              <span className="native-quick__actions">
                {isReady && inst ? (
                  <Btn
                    size="sm"
                    variant="secondary"
                    disabled={busy || acting !== null}
                    onClick={() => void quickUnload(inst.id, m.model)}
                  >
                    {tr('Unload')}
                  </Btn>
                ) : (
                  <Btn
                    size="sm"
                    variant={isSelected ? 'primary' : 'secondary'}
                    disabled={busy || acting !== null || isLoading}
                    onClick={() => void quickLoad(m)}
                  >
                    {tr(isLoading ? 'Loading…' : 'Load')}
                  </Btn>
                )}
                <Btn
                  size="sm"
                  variant="ghost"
                  icon="sliders"
                  title={tr('Expert settings')}
                  disabled={busy}
                  onClick={() => onOpenOptions(m.model)}
                />
              </span>
            </div>
          );
        })}
      </div>

      {error ? <ErrorNotice message={error} onDismiss={() => setError('')} /> : null}
    </section>
  );
}
