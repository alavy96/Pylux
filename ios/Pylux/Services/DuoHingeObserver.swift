// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
// iPhone Duo hinge status observer for portrait tabletop mode.

import Foundation
import ObjectiveC
import UIKit

enum DuoHingeStatus: Int, Equatable {
    case unknown = 0
    case closed = 1
    case partiallyOpen = 2
    case fullyOpen = 3
}

@MainActor
final class DuoHingeObserver: ObservableObject {
    static let shared = DuoHingeObserver()

    @Published private(set) var isFoldableIPhone = false
    @Published private(set) var hingeStatus: DuoHingeStatus = .unknown

    private static var interactionKey: UInt8 = 0
    private var started = false

    private init() {}

    func attachToActiveWindows() {
        #if os(iOS) && compiler(>=6.4)
        if #available(iOS 27.1, *), UIDevice.current.userInterfaceIdiom == .phone {
            if !started {
                started = true
                NotificationCenter.default.addObserver(
                    self,
                    selector: #selector(handleWindowOrSceneChange(_:)),
                    name: UIWindow.didBecomeKeyNotification,
                    object: nil
                )
                NotificationCenter.default.addObserver(
                    self,
                    selector: #selector(handleWindowOrSceneChange(_:)),
                    name: UIScene.didActivateNotification,
                    object: nil
                )
            }
            for scene in UIApplication.shared.connectedScenes {
                guard let windowScene = scene as? UIWindowScene else { continue }
                for window in windowScene.windows {
                    installIfNeeded(in: window)
                }
            }
        }
        #endif
    }

    @objc private func handleWindowOrSceneChange(_ notification: Notification) {
        attachToActiveWindows()
    }

    #if os(iOS) && compiler(>=6.4)
    @available(iOS 27.1, *)
    private func installIfNeeded(in window: UIWindow) {
        guard window.windowScene?.session.role == .windowApplication,
              objc_getAssociatedObject(window, &Self.interactionKey) == nil else {
            return
        }
        let interaction = UIHingeInteraction { [weak self] interaction, update in
            Task { @MainActor [weak self] in
                guard let self,
                      let attachedWindow = interaction.view as? UIWindow,
                      attachedWindow.windowScene != nil,
                      !attachedWindow.isHidden else {
                    return
                }
                guard let hinge = update.hinge else { return }
                if !self.isFoldableIPhone {
                    self.isFoldableIPhone = true
                }
                let next = DuoHingeStatus(rawValue: Int(hinge.status.rawValue)) ?? .unknown
                if self.hingeStatus != next {
                    self.hingeStatus = next
                }
            }
        }
        objc_setAssociatedObject(window, &Self.interactionKey, interaction, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        window.addInteraction(interaction)
    }
    #endif
}
