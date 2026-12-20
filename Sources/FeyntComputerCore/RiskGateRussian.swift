import Foundation

// Diana addition (not in upstream Freefall): the risk gate matched English labels only, while
// Roman's apps are partly in Russian. Russian inflects, so these match word stems, not whole words.
// A stem that is too wide costs one extra question; a missing one lets a "Отправить" click through
// unasked, so the lists lean wide.
// @s5d:decision decision.diana.computer-use-layer
extension RiskGate {

    /// First-word stems of buttons that send, publish, pay or delete ("Отправить", "Удалить навсегда").
    static let russianRiskyStems = [
        "отправ", "опубликова", "публикова", "ответить", "переслать", "купить", "оплат", "заплат",
        "оформить", "заказать", "перевести", "удал", "стереть", "сотри", "очистить", "выйти", "выход",
        "отписат", "деинстал",
    ]

    /// Whole-word label beginnings that are risky only together ("Переместить в корзину").
    static let russianRiskyPhrases: [[String]] = [["переместить", "в", "корзину"], ["в", "корзину"]]

    static func isRussianRisky(_ words: [String]) -> Bool {
        guard let first = words.first else { return false }
        return russianRiskyStems.contains(where: first.hasPrefix)
            || russianRiskyPhrases.contains(where: { words.starts(with: $0) })
    }

    /// Generic confirm buttons of a warning dialog, whole label.
    static let russianConfirmLabels: Set<String> = [
        "ок", "да", "продолжить", "подтвердить", "разрешить", "согласен", "согласна", "принять", "я понимаю",
    ]

    /// Words that start a confirm button ("Да, удалить").
    static let russianConfirmWords: Set<String> = ["да", "ок", "продолжить", "подтвердить"]

    /// Stems that make a short dialog button destructive or outward-facing wherever they are in it.
    static let russianCommittingStems = [
        "удал", "стер", "замен", "перезапис", "очист", "отправ", "оплат", "купи", "покуп", "деинстал",
    ]

    /// First words of buttons that back out ("Отмена", "Не удалять", "Оставить").
    static let russianBackOutWords: Set<String> = ["отмена", "отменить", "нет", "закрыть", "назад", "оставить", "не"]

    /// nil: the label is not Russian-decidable; true or false: it does or doesn't accept a warning.
    static func russianAcceptsDialogWarning(_ words: [String]) -> Bool? {
        guard let first = words.first, first.unicodeScalars.contains(where: { (0x0400...0x04FF).contains($0.value) }) else { return nil }
        if russianBackOutWords.contains(first) { return false }
        if russianConfirmLabels.contains(words.joined(separator: " ")) || russianConfirmWords.contains(first) { return true }
        return words.count <= 5 && words.contains { word in russianCommittingStems.contains(where: word.hasPrefix) }
    }

    /// Stems of a warning that a confirm button would accept.
    static let russianWarningStems = [
        "удал", "безвозврат", "нельзя отменить", "невозможно отменить", "не может быть отмен", "отправ", "оплат",
        "покупк", "перезапис", "заменить", "будут потеряны", "будет потерян", "очистить корзину", "выйти из",
    ]

    static func hasRussianWarning(_ lowered: String) -> Bool {
        russianWarningStems.contains { lowered.contains($0) }
    }
}
