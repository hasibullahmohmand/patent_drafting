import pytest
from pydantic import ValidationError

from packages.domain import DomainModel


class ExampleModel(DomainModel):
    name: str
    quantity: int


def test_valid_data():
    model = ExampleModel(name="gövde", quantity=1)

    assert model.name == "gövde"
    assert model.quantity == 1


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        ExampleModel(
            name="gövde",
            quantity=1,
            unknown_field="value",
        )


def test_invalid_type_is_rejected():
    with pytest.raises(ValidationError):
        ExampleModel(name="gövde", quantity="1")


def test_assignment_is_validated():
    model = ExampleModel(name="gövde", quantity=1)

    with pytest.raises(ValidationError):
        model.quantity = "invalid"


def test_whitespace_is_removed():
    model = ExampleModel(name="  gövde  ", quantity=1)

    assert model.name == "gövde"


def test_json_schema_forbids_extra_fields():
    schema = ExampleModel.model_json_schema()

    assert schema["additionalProperties"] is False
