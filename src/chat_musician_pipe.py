# Run `export HF_HUB_OFFLINE=1` to work offline during the terminal session
 
from transformers import pipeline

# 1. Initialize your pipeline
pipe = pipeline(
    "text-generation",
    model="m-a-p/ChatMusician",
    # model_kwargs={"local_files_only": True}
)

# 2. Format your prompt using ChatMusician's expected template
# instruction = "Develop a musical piece using the given chord progression. 'Dm', 'C', 'Dm', 'Dm', 'C', 'Dm', 'C', 'Dm'"
# instruction = "Develop a musical piece using the given chord progression. 'Am', 'Dm', 'G', 'C', 'F', 'Bdim', 'Esus4', 'E'"
# instruction = "Develop a musical piece using the given chord progression. 'Dm', 'Dm', 'Bb', 'Bb', 'C', 'F', 'A7', 'Dm'"
# instruction = "Develop a musical piece using the given chord progression. 'F', 'B', 'E', 'A', 'D', 'G', 'C', 'C'"
# instruction = "Develop a musical piece using the given chord progression. 'C', 'F', 'B', 'E', 'A', 'D', 'G', 'G'"
instruction = "Develop a musical piece using the given chord progression. Verse: F -> Em7 -> A7 -> Dm -> Dm/C -> Bb -> C7 -> F. Chorus: Em7 -> A7 -> Dm C Bb -> G7 -> C7 -> F"
# instruction = "Develop a musical piece using the given chord progression. 'E', 'E, 'E', 'E', 'A', 'C7', 'B7', 'E'"

prompt = f"Human: {instruction} </s> Assistant: "

# 3. Run the pipeline to generate text (ABC notation)
outputs = pipe(
    prompt,
    max_new_tokens=512,
    temperature=0.2,
    top_k=40,
    top_p=0.9,
    do_sample=True,
    repetition_penalty=1.1,
)

# 4. Print the raw output text containing the ABC notation score
generated_text = outputs[0]["generated_text"]
print("Generated Output:\n")
print(generated_text)

"""
Human: Develop a musical piece using the given chord progression. 'Dm', 'C', 'Dm', 'Dm', 'C', 'Dm', 'C', 'Dm' </s> Assistant: X:1
L:1/8
M:4/4
K:Dmin
"Dm" D2 A,D FEFG | Ad^ce d2 de | f2 df"C" edcA |"Dm" dcAG FDEC |"Dm" D2 A,D FEFG | Ad^ce d2 de |
 f2 gf"C" edcA |"Dm" dcAG FD D2 ::"Dm" Ad d2 fded |"Am" c2 Gc EcGc |"Dm" Ad d2 fded |
"Am" cBcd ed d2 |"Dm" a2 ^ga ABcA |"C" dcAG FDDE |"Dm" FGAF"Gm" GABG |"Am" A(3Bcd AGFE :|
"""

"""
Human: Develop a musical piece using the given chord progression. 'Am', 'Dm', 'G', 'C', 'F', 'Bdim', 'Esus4', 'E' </s> Assistant: X:1
L:1/8
Q:1/4=100
M:2/4
K:Amin
|:"Am" A, z C z | E z A z | c4- | c4 | dc Bc | BA ^GA |"E7" B4- | BE FE |"E7" E3 E | E^G GF | 
"Am" (E4 | C2) DC |"E7" B,2 B2 | EF ED |1"Am" C4 | A,2 B,2 :|2"Am" A,4- | A,4 |]: 
[K:C]"G" G2 A2 | B2 c2 |"C" e4- | e4 | ef ed | cB AG |"F" A4- | A4 |"Bdim" _B2 c2 | d2 e2 | f4- | 
 f4 | fg fe | dc BA |1"E" ^G4 |"Ebdim" _B4 :|2"Am" A4- | A4 |]
 """

"""
Human: Develop a musical piece using the given chord progression. 'Dm', 'Dm', 'Bb', 'Bb', 'C', 'F', 'A7', 'Dm' </s> Assistant: X:1
L:1/8
M:2/4
K:Dmin
|:"Dm" D z F z | A z d z | f4- | f4 | gf ef | ed ^cd |"A7" e4- | eA BA |"A7" A3 ^c e3 d | 
 (3^cde (3dcB | A4 | ed ^cB | AG FE |1"Dm" D4 | (3A^GF (3FED :|2"Dm" D4- | !fermata!D4 |]: 
"Dm" Ad"^(A7)" fe |"Dm" dc"D7" BA |"Gm" AB BB | B4 | GB ed |"^(A7)" ^cB AG |"Dm" ^GA AA | A4 | 
"A7" AB ^cd | ef (3fed | ^c4- | c4 | ed ^cB | AG FE |"Dm" D4- | D2 z2 ::"Dm" z2 a^g | a2"Gm" b2 | 
"Dm" a3 f | d4 |"Gm" b3 a |"C7" ga b[c'g] |"F" a4- | a4 |"Gm" ba g2 | gf e2 |"A7" gf e2 | ed ^c2 | 
 AB ^cd | ef ^ce |1"Dm" d4 | (3a^gf (3fed :|2"Dm" d4 | fd"^da Capo" AF |]
"""

"""
Human: Develop a musical piece using the given chord progression. 'F', 'B', 'E', 'A', 'D', 'G', 'C', 'C' </s> Assistant: X:1
L:1/8
M:2/4
K:none
[K:D] F |:"D" AA/A/ AB | d2 FF | AA/A/ AG |"A7" F2 E2 | c2 EF | G2 F2 |1"D" BA"A7" AG | 
"D" FA DF :|2"A7" BA Ac |"D" dd d z ||"D" A/A/A/A/ AB | d2 F2 | A/A/A/A/ AG |"A7" F2 E2 | 
 c/c/c/c/ ce | G2 F2 | e>d cc |"D" dd d z | A/A/A/A/ AB | d2 F2 | A/A/A/A/ AG |"A7" F2 E2 | c2 EF | 
 G2 F2 | e>d cc |"D" dd d z |]
"""

"""
Human: Develop a musical piece using the given chord progression. 'C', 'F', 'B', 'E', 'A', 'D', 'G', 'G' </s> Assistant: X:1
L:1/8
M:2/4
K:C
"^A""C" ee/d/"F" cA |"G7" G/B/B/d/ ff/d/ | dd/c/ BG |"C" g/c'/c'/e/ gg/f/ | ee/d/"F" cA | 
"G7" G/B/B/d/ ff/d/ | dd/c/ BG |1"C" ce c z :|2"C" ce cg |:"^B""G7" ag f/e/d/e/ |"C" Pdc a2 | 
"G7" PGB d2 |"C" PGE c2 |"G7" ag f/e/d/e/ |"C" Pdc a2 |"G7" PGB d>e |1"C" cc cg :|2"C" cc c z |]
"""
