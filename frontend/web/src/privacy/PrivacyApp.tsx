import { useEffect } from 'react';
import faviconUrl from '../../../common/assets/favicon.svg';
import { LangToggle } from '../components/LangToggle';
import { getWebMessages, useLocale } from '../i18n';

export function PrivacyApp() {
  const { locale, cycle, toggleLabel, toggleTitle } = useLocale();
  const msg = getWebMessages(locale);

  useEffect(() => {
    document.title = `FeatherOCR · ${msg.privacyTitle}`;
  }, [msg.privacyTitle]);

  return (
    <div className="privacy-page">
      <header className="privacy-header">
        <a className="privacy-brand" href="./">
          <img src={faviconUrl} alt="" width={20} height={20} />
          <span>FeatherOCR</span>
        </a>
        <nav className="privacy-nav">
          <a className="privacy-back" href="./">
            {msg.backToDemo}
          </a>
          <LangToggle label={toggleLabel} title={toggleTitle} onClick={cycle} />
        </nav>
      </header>

      <article className="privacy-card">
        <h1>{msg.privacyTitle}</h1>
        <p className="privacy-updated">{msg.privacyUpdated}</p>
        <p className="privacy-text">{msg.privacyIntro}</p>

        {msg.privacySections.map((section) => (
          <section key={section.heading}>
            <h2>{section.heading}</h2>
            {section.body && <p className="privacy-text">{section.body}</p>}
            {section.items && (
              <ul className="privacy-list">
                {section.items.map((item, idx) => (
                  <li key={idx}>
                    {item.code && <code>{item.code}</code>}
                    {item.code ? ': ' : ''}
                    {item.text}
                  </li>
                ))}
              </ul>
            )}
          </section>
        ))}

        <section>
          <h2>{locale === 'zh_CN' ? '4. 联系方式' : '4. Contact'}</h2>
          <p className="privacy-text">
            {msg.privacyContactPrefix}
            <a href="mailto:MR-Addict@qq.com">MR-Addict@qq.com</a>
            {msg.privacyContactMiddle}
            <a href="https://github.com/MR-Addict/featherocr">github.com/MR-Addict/featherocr</a>
            {locale === 'zh_CN' ? '。' : '.'}
          </p>
        </section>
      </article>

      <footer className="privacy-footer">
        <a href="https://github.com/MR-Addict/featherocr">FeatherOCR · Apache-2.0</a>
      </footer>
    </div>
  );
}
