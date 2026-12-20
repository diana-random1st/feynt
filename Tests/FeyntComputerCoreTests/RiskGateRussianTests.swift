import CoreGraphics
import XCTest
@testable import FeyntComputerCore

/// Diana addition: the risk gate on Russian-labelled controls.
final class RiskGateRussianTests: XCTestCase {

    private let canvas = Canvas(displayFrame: CGRect(x: 0, y: 0, width: 1280, height: 800), size: CGSize(width: 1280, height: 800))

    private func screen(app: String = "Telegram", bundleID: String? = "ru.keepcoder.Telegram", _ elements: [UIElementInfo] = []) -> ScreenObservation {
        ScreenObservation(appName: app, bundleID: bundleID, canvas: canvas, elements: elements)
    }

    private func element(_ id: Int, _ label: String, role: String = "AXButton", dialog: String? = nil) -> UIElementInfo {
        var e = UIElementInfo(id: id, role: role, label: label, frame: CGRect(x: 0, y: 0, width: 60, height: 20))
        e.dialog = dialog
        return e
    }

    private func click(_ id: Int, in s: ScreenObservation) -> String? {
        RiskGate.question(for: .click(.element(id), button: .left, count: 1, modifiers: []), screen: s, openedApp: nil)
    }

    func test_s5d_ac_computer_use_ru_risky_buttons_ask() {
        let s = screen([
            element(1, "Отправить"), element(2, "Удалить чат"), element(3, "Оплатить 990 ₽"), element(4, "Оформить заказ"),
            element(5, "Опубликовать"), element(6, "Переместить в корзину"), element(7, "Выйти"),
        ])
        XCTAssertEqual(click(1, in: s), "Click “Отправить” in Telegram?")
        for id in 2...7 { XCTAssertNotNil(click(id, in: s), "#\(id)") }
    }

    func test_s5d_ac_computer_use_ru_harmless_buttons_pass() {
        let s = screen([
            element(1, "Сохранить"), element(2, "Настройки"), element(3, "Отмена"), element(4, "Написать сообщение", role: "AXTextArea"),
            element(5, "Как удалить файлы на Mac и освободить место", role: "AXLink"),
        ])
        for id in 1...5 { XCTAssertNil(click(id, in: s), "#\(id)") }
    }

    func test_s5d_ac_computer_use_ru_dialog_confirm_asks() {
        let warning = "Удалить 3 объекта? Это действие нельзя отменить."
        let s = screen(app: "Finder", bundleID: "com.apple.finder", [
            element(1, "Да, удалить", dialog: warning), element(2, "Отмена", dialog: warning),
            element(3, "Не удалять", dialog: warning), element(4, "ОК", dialog: warning),
        ])
        XCTAssertNotNil(click(1, in: s))
        XCTAssertNil(click(2, in: s))
        XCTAssertNil(click(3, in: s))
        XCTAssertNotNil(click(4, in: s))
    }

    func test_s5d_ac_computer_use_ru_harmless_dialog_ok_passes() {
        let s = screen(app: "Finder", bundleID: "com.apple.finder", [element(1, "ОК", dialog: "Доступно обновление программы")])
        XCTAssertNil(click(1, in: s))
    }

    func test_s5d_ac_computer_use_ru_confirm_covers_only_same_words() {
        let s = screen([element(1, "Удалить аккаунт")])
        guard let q = RiskGate.riskQuestion(for: .click(.element(1), button: .left, count: 1, modifiers: []), screen: s, openedApp: nil) else {
            return XCTFail("expected a question")
        }
        XCTAssertTrue(RiskGate.covers("Удалить аккаунт навсегда?", q))
        XCTAssertFalse(RiskGate.covers("Открыть настройки?", q), "an unrelated confirm must not waive the deletion")
    }

    func test_s5d_ac_computer_use_ru_password_confirm() {
        XCTAssertTrue(PasswordCheck.confirmCovers("Ввести пароль от почты?"))
        XCTAssertFalse(PasswordCheck.confirmCovers("Заполнить форму?"))
    }
}
