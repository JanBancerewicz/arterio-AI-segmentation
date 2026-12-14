import styles from './AdvancedSettings.module.css';

type AdvancedSettingsProps = {
    ttaEnabled: boolean;
    setTtaEnabled: (enabled: boolean) => void;
}


export const AdvancedSettings = (props : AdvancedSettingsProps) => {

    return (
        <details className={styles.settings}>
            <summary className={styles.summary}>Parametry zaawansowane</summary>

            <div className={styles.content}>
                <label className={styles.checkbox}>
                    <input type="checkbox" className={styles.checkboxInput} checked={props.ttaEnabled} onChange={(e) => {props.setTtaEnabled(e.target.checked)}} />
                    <span>
                        <span className={styles.label}>TTA (test-time augmentation)</span>
                        <span className={styles.help}>Dokładniejszy wynik kosztem dłuższego przetwarzania.</span>
                    </span>
                </label>
            </div>
        </details>
    )
}
