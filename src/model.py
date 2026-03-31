from torch import nn
import timm

def get_model(
    backbone: str,
    pretrained: bool,
    dropout: float,
    num_classes: int,
) -> nn.Module:
    model = timm.create_model(
        backbone,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout,
    )

    if hasattr(model, "classifier") and hasattr(model.classifier, "in_features"):
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        model._classifier_name = "classifier"

    elif hasattr(model, "fc") and hasattr(model.fc, "in_features"):
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        model._classifier_name = "fc"

    elif hasattr(model, "head") and hasattr(model.head, "in_features"):
        in_features = model.head.in_features
        model.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        model._classifier_name = "head"

    else:
        raise ValueError(f"Unsupported backbone classifier structure: {backbone}")

    return model


def _get_classifier(model: nn.Module) -> nn.Module:
    classifier_name = getattr(model, "_classifier_name", None)
    if classifier_name is None:
        raise ValueError("Model does not define _classifier_name")
    return getattr(model, classifier_name)


def freeze_backbone(model: nn.Module) -> None:
    """
    Freeze everything except the classifier head.
    """
    classifier = _get_classifier(model)

    for param in model.parameters():
        param.requires_grad = False

    for param in classifier.parameters():
        param.requires_grad = True