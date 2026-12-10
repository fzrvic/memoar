---
service: api-models
topic: pydantic
last_updated: 2022-09-01
version: "1.10"
---

# Pydantic v1 Validation Notes (2022)

> Note: Written for Pydantic 1.x; check newer major releases before adopting in new services.

## Model Serialization & Validators

- Serialize a `BaseModel` to a dictionary with `model.dict()` and parse raw dicts with `Model.parse_obj(data)`.
- Define field validators using `@validator("field_name")` and root validators using `@root_validator`.
