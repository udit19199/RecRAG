Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 4 items.

=== ITEM id=670235074b794816 ===
Gold sentences and facts:
Sentence 0: Simplified reaction : C H O ( s ) + 6 O ( g ) → 6 CO ( g ) + 6 H O ( l ) + heat ΔG = − 2880 kJ per mol of C H O
  Fact 0.0: The simplified reaction is C H O (s) + 6 O (g) → 6 CO (g) + 6 H O (l) + heat.
  Fact 0.1: The free energy change ΔG is −2880 kJ per mol of C H O.

Retrieved items:
<item 1>
Cellular respiration
The electrons are finally transferred to exogenous oxygen and , with the addition of two protons , water is formed . Efficiency of ATP production The table
below describes the reactions involved when one glucose molecule is fully oxidized into carbon dioxide . It is assumed that all the reduced coenzymes are
oxidized by the electron transport chain and used for oxidative phosphorylation . Step coenzyme yield ATP yield Source of ATP Glycolysis preparatory phase − 2
Phosphorylation of glucose and fructose 6 - phosphate uses two ATP from the cytoplasm .
</item 1>

<item 2>
Aerobic cellular respiration converts glucose and oxygen into carbon dioxide, water, heat, and about 36 ATP; its overall reaction has ΔG ≈ −2880 kJ/mol glucose.
Glycolysis in the cytoplasm yields 2 net ATP and pyruvate. Pyruvate becomes acetyl-CoA, releasing CO₂; the Krebs cycle produces more CO₂, 2 ATP, NADH, and
FADH₂. These carriers deliver electrons
</item 2>

<item 3>
Cellular respiration
Obviously this reduces the theoretical efficiency of the whole process and the likely maximum is closer to 28 -- 30 ATP molecules . In practice the efficiency
may be even lower because the inner membrane of the mitochondria is slightly leaky to protons . Other factors may also dissipate the proton gradient creating an
apparently leaky mitochondria . An uncoupling protein known as thermogenin is expressed in some cell types and is a channel that can transport protons . When
this protein is active in the inner membrane it short circuits the coupling between the electron transport chain and ATP synthesis . The potential energy from
the proton gradient is not used to make ATP but generates heat . This is particularly important in brown fat thermogenesis of newborn and hibernating mammals .
Stoichiometry of aerobic respiration and most known fermentation types in eucaryotic cell . Numbers in circles indicate counts of carbon atoms in molecules , C6
is glucose C H O , C1 carbon dioxide CO . Mitochondrial outer membrane is omitted .
</item 3>

<item 4>
Cellular respiration
So the final stoichiometry is 1 NADH + H : 10 H : 10 / 4 ATP = 1 NADH + H : 2.5 ATP 1 FADH : 6 H : 6 / 4 ATP = 1 FADH : 1.5 ATP ATP : NADH + H coming from
glycolysis ratio during the oxidative phosphorylation is 1.5 , as for FADH , if hydrogen atoms ( 2H + 2e ) are transferred from cytosolic NADH + H to
mitochondrial FAD by the glycerol phosphate shuttle located in the inner mitochondrial membrane . 2.5 in case of malate - aspartate shuttle transferring
hydrogen atoms from cytosolic NADH + H to mitochondrial NAD So finally we have , per molecule of glucose Substrate - level phosphorylation : 2 ATP from
glycolysis + 2 ATP ( directly GTP ) from Krebs cycle Oxidative phosphorylation 2 NADH + H from glycolysis : 2 × 1.5 ATP ( if glycerol phosphate shuttle
transfers hydrogen atoms ) or 2 × 2.
</item 4>

<item 5>
Cellular respiration
Biology textbooks often state that 38 ATP molecules can be made per oxidised glucose molecule during cellular respiration ( 2 from glycolysis , 2 from the Krebs
cycle , and about 34 from the electron transport system ) . However , this maximum yield is never quite reached because of losses due to leaky membranes as well
as the cost of moving pyruvate and ADP into the mitochondrial matrix , and current estimates range around 29 to 30 ATP per glucose . Aerobic metabolism is up to
15 times more efficient than anaerobic metabolism ( which yields 2 molecules ATP per 1 molecule glucose ) . However some anaerobic organisms , such as
methanogens are able to continue with anaerobic respiration , yielding more ATP by using other inorganic molecules ( not oxygen ) as final electron acceptors in
the electron transport chain . They share the initial pathway of glycolysis but aerobic metabolism continues with the Krebs cycle and oxidative phosphorylation
. The post-glycolytic reactions take place in the mitochondria in eukaryotic cells , and in the cytoplasm in prokaryotic cells . Aerobic respiration summed up 1
.
</item 5>

<item 6>
Cellular respiration
Contents ( hide ) 1 Aerobic respiration 1.1 Aerobic respiration summed up 1.2 Glycolysis 1.3 Oxidative decarboxylation of pyruvate 1.4 Citric acid cycle 1.5
Oxidative phosphorylation 2 Efficiency of ATP production 3 Fermentation 4 Anaerobic respiration 5 See also 6 References 7 External links Aerobic respiration
Aerobic respiration ( red arrows ) is the main means by which both fungi and animals utilize chemical energy in the form of organic compounds that were
previously created through photosynthesis ( green arrow ) . Aerobic respiration requires oxygen ( O ) in order to create ATP . Although carbohydrates , fats ,
and proteins are consumed as reactants , it is the preferred method of pyruvate breakdown in glycolysis and requires that pyruvate enter the mitochondria in
order to be fully oxidized by the Krebs cycle .
</item 6>

<item 7>
Cellular respiration
Isocitrate is modified to become α - ketoglutarate ( 5 carbons ) , succinyl - CoA , succinate , fumarate , malate , and , finally , oxaloacetate . The net gain
of high - energy compounds from one cycle is 3 NADH , 1 FADH , and 1 GTP ; the GTP may subsequently be used to produce ATP . Thus , the total yield from 1
glucose molecule ( 2 pyruvate molecules ) is 6 NADH , 2 FADH , and 2 ATP . Oxidative phosphorylation Main articles : Oxidative phosphorylation , Electron
transport chain , Electrochemical gradient , and ATP synthase In eukaryotes , oxidative phosphorylation occurs in the mitochondrial cristae . It comprises the
electron transport chain that establishes a proton gradient ( chemiosmotic potential ) across the boundary of inner membrane by oxidizing the NADH produced from
the Krebs cycle . ATP is synthesized by the ATP synthase enzyme when the chemiosmotic gradient is used to drive the phosphorylation of ADP .
</item 7>

<item 8>
Cellular respiration theoretically yields 38 ATP per glucose, but transport costs and membrane leakage reduce typical estimates to about 29–32. Glycolysis uses
2 ATP, then produces 4 ATP and 2 NADH, for a net 2 ATP; pyruvate oxidation and the Krebs cycle produce further reduced coenzymes and 2 GTP. Oxidative
phosphorylation yields about 2.5 ATP/NADH and 1.5/FADH
</item 8>

<item 9>
When oxygen is absent, fermentation regenerates NAD⁺ by oxidizing NADH, allowing glycolysis to continue and removing pyruvate. Muscles convert pyruvate to
lactate via reversible lactate dehydrogenase; lactate can later support liver glycogen production. Yeast produce ethanol and carbon dioxide. Fermentation yields
just 2 ATP per glucose through substrate-level phosphorylation, versus about 38 in aerobic respiration, because its products retain energy.
</item 9>

<item 10>
Modern estimates place aerobic respiration at about 30–32 ATP per glucose, rather than 36–38; practical yields may fall to 28–30 because proton leaks dissipate
the gradient. Oxidative phosphorylation yields roughly 2.5 ATP/NADH and 1.5 ATP/FADH₂: pumping 10 or 6 protons, respectively, against a net cost of about 4
protons per ATP. Thermogenin can uncouple electron transport from ATP
</item 10>

<item 11>
Aerobic respiration yields about 30 ATP per glucose with the glycerol-phosphate shuttle, or 32 with the malate–aspartate shuttle: 4 ATP from glycolysis and
substrate-level phosphorylation, 3 or 5 ATP from glycolytic NADH, 20 from 8 NADH produced during pyruvate oxidation and the Krebs cycle, and 3 from 2
Krebs-cycle FADH₂. Without oxygen, py
</item 11>

<item 12>
Cellular respiration
The products of this process are carbon dioxide and water , but the energy transferred is used to break bonds in ADP as the third phosphate group is added to
form ATP ( adenosine triphosphate ) , by substrate - level phosphorylation , NADH and FADH Simplified reaction : C H O ( s ) + 6 O ( g ) → 6 CO ( g ) + 6 H O (
l ) + heat ΔG = − 2880 kJ per mol of C H O The negative ΔG indicates that the reaction can occur spontaneously . The potential of NADH and FADH is converted to
more ATP through an electron transport chain with oxygen as the `` terminal electron acceptor '' . Most of the ATP produced by aerobic cellular respiration is
made by oxidative phosphorylation . This works by the energy released in the consumption of pyruvate being used to create a chemiosmotic potential by pumping
protons across a membrane . This potential is then used to drive ATP synthase and produce ATP from ADP and a phosphate group .
</item 12>

<item 13>
Cellular respiration
However , if oxygen is not present , fermentation of the pyruvate molecule will occur . In the presence of oxygen , when acetyl - CoA is produced , the molecule
then enters the citric acid cycle ( Krebs cycle ) inside the mitochondrial matrix , and is oxidized to CO while at the same time reducing NAD to NADH . NADH can
be used by the electron transport chain to create further ATP as part of oxidative phosphorylation . To fully oxidize the equivalent of one glucose molecule ,
two acetyl - CoA must be metabolized by the Krebs cycle . Two waste products , H O and CO , are created during this cycle . The citric acid cycle is an 8 - step
process involving 18 different enzymes and co-enzymes . During the cycle , acetyl - CoA ( 2 carbons ) + oxaloacetate ( 4 carbons ) yields citrate ( 6 carbons )
, which is rearranged to a more reactive form called isocitrate ( 6 carbons ) .
</item 13>

<item 14>
Cellular respiration
Mitochondrial outer membrane is omitted . According to some of newer sources the ATP yield during aerobic respiration is not 36 -- 38 , but only about 30 -- 32
ATP molecules / 1 molecule of glucose , because : ATP : NADH + H and ATP : FADH ratios during the oxidative phosphorylation appear to be not 3 and 2 , but 2.5
and 1.5 respectively . Unlike in the substrate - level phosphorylation , the stoichiometry here is difficult to establish . ATP synthase produces 1 ATP / 3 H.
However the exchange of matrix ATP for cytosolic ADP and Pi ( antiport with OH or symport with H ) mediated by ATP -- ADP translocase and phosphate carrier
consumes 1 H / 1 ATP as a result of regeneration of the transmembrane potential changed during this transfer , so the net ratio is 1 ATP : 4 H . The
mitochondrial electron transport chain proton pump transfers across the inner membrane 10 H / 1 NADH + H ( 4 + 2 + 4 ) or 6 H / 1 FADH ( 2 + 4 ) .
</item 14>

<item 15>
Cellular respiration
5 ATP ( if glycerol phosphate shuttle transfers hydrogen atoms ) or 2 × 2.5 ATP ( malate - aspartate shuttle ) 2 NADH + H from the oxidative decarboxylation of
pyruvate and 6 from Krebs cycle : 8 × 2.5 ATP 2 FADH from the Krebs cycle : 2 × 1.5 ATP Altogether this gives 4 + 3 ( or 5 ) + 20 + 3 = 30 ( or 32 ) ATP per
molecule of glucose The total ATP yield in ethanol or lactic acid fermentation is only 2 molecules coming from glycolysis , because pyruvate is not transferred
to the mitochondrion and finally oxidized to the carbon dioxide ( CO ) , but reduced to ethanol or lactic acid in the cytoplasm . Fermentation Main article :
Fermentation Without oxygen , pyruvate ( pyruvic acid ) is not metabolized by cellular respiration but undergoes a process of fermentation .
</item 15>

<item 16>
Cellular respiration
Glycolysis pay - off phase Substrate - level phosphorylation 2 NADH 3 or 5 Oxidative phosphorylation : Each NADH produces net 1.5 ATP ( instead of usual 2.5 )
due to NADH transport over the mitochondrial membrane Oxidative decarboxylation of pyruvate 2 NADH 5 Oxidative phosphorylation Krebs cycle Substrate - level
phosphorylation 6 NADH 15 Oxidative phosphorylation 2 FADH Oxidative phosphorylation Total yield 30 or 32 ATP From the complete oxidation of one glucose
molecule to carbon dioxide and oxidation of all the reduced coenzymes . Although there is a theoretical yield of 38 ATP molecules per glucose during cellular
respiration , such conditions are generally not realized because of losses such as the cost of moving pyruvate ( from glycolysis ) , phosphate , and ADP (
substrates for ATP synthesis ) into the mitochondria . All are actively transported using carriers that utilize the stored energy in the proton electrochemical
gradient .
</item 16>

<item 17>
Cellular respiration
Aerobic respiration summed up 1 . Glycolysis : -- - 2 ATPs + Glucose → 2 Pyruvic Acid + 4 Hydrogen + 4 ATPs 2 . Formation of Acetyl CoA : -- - 2 Pyruvic Acid +
2 CoA → 2 Acetyl CoA + 2 Carbon Dioxide + 2 Hydrogen 3 . Krebs Cycle : -- - 2 Acetyl CoA + 3 O2 → 6 Hydrogen + 4 Carbon Dioxide + 2 ATPs 4 . Electron Transport
System : -- - 12 Hydrogen + 3 O2 → 6 Water + 32 ATPs Overall Reaction : -- - Glucose + 6 O2 → 6 Carbon Dioxide + 6 Water + 36 ATPs Glycolysis Out of the
cytoplasm it goes into the Krebs cycle with the acetyl CoA . It then mixes with CO and makes 2 ATP , NADH , and FADH . From there the NADH and FADH go into the
NADH reductase , which produces the enzyme .
</item 17>

<item 18>
Cellular respiration oxidizes fuels to make ATP. Glycolysis in the cytosol yields 2 net ATP and 2 NADH per glucose. With oxygen, pyruvate becomes acetyl-CoA and
enters the mitochondrial Krebs cycle, which produces 6 NADH, 2 FADH₂, and 2 GTP per glucose. Oxidative phosphorylation uses these carriers and a proton gradient
to yield about 30–32 ATP overall (sometimes less
</item 18>

<item 19>
Cellular respiration oxidizes biological fuels to produce ATP. Aerobic respiration uses oxygen and fully breaks down pyruvate in mitochondria through pyruvate
oxidation, the citric acid cycle, and oxidative phosphorylation; glycolysis begins the process. During brief intense activity, muscle cells may supplement
aerobic ATP production with fermentation. Some microorganisms instead use anaerobic respiration, relying on inorganic electron acceptors such as nitrate or
sulfate rather than oxygen or pyruv
</item 19>

<item 20>
Glycolysis occurs in the cytosol with or without oxygen. It uses two ATP and produces four, yielding a net two ATP per glucose; aerobic conditions produce
pyruvate, while anaerobic conditions in humans produce lactate. Pyruvate and phosphate enter mitochondria via transporters, and ADP/ATP exchange uses the
inner-membrane translocase. The proton electrochemical gradient drives ATP synthesis, requiring more than three protons per ATP. In res
</item 20>
=== END ITEM id=670235074b794816 ===

=== ITEM id=ab1e803244793d06 ===
Gold sentences and facts:
Sentence 0: Group 3 in the periodic table Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium Silicon Phosphorus Sulfur Chlorine Argon Potassium Calcium Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton Rubidium Strontium Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium Rhodium Palladium Silver Cadmium Indium Tin Antimony Tellurium Iodine Xenon Caesium Barium Lanthanum Cerium Praseodymium Neodymium Promethium Samarium Europium Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium Lutetium Hafnium Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury ( element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium Uranium Neptunium Plutonium Americium Curium Berkelium Californium Einsteinium Fermium Mendelevium Nobelium Lawrencium Rutherfordium Dubnium Seaborgium Bohrium Hassium Meitnerium Darmstadtium Roentgenium Copernicium Nihonium Flerovium Moscovium Livermorium Tennessine Oganesson alkaline earth metals ← → group 4 IUPAC group number Name by element scandium group CAS group number ( US , pattern A-B-A ) IIIB old IUPAC number ( Europe , pattern A-B ) IIIA ↓ Period Scandium ( Sc ) 21 Transition metal 5 Yttrium ( Y ) 39 Transition metal 6 Lanthanum ( La * ) 57 Lanthanide 7 Actinium ( Ac * ) 89 Actinide * Whether the elements lutetium ( Lu ) and lawrencium ( Lr ) , in period 6 and 7 , are in group 3 is disputed . The grouping used in this article places La and Ac in group 3 , which is the most common form . For other groupings , see group 3 borders . Legend primordial element synthetic element Atomic number color : black = solid
  Fact 0.0: The periodic table has a group 3.
  Fact 0.1: The text lists the element names from Hydrogen through Oganesson.
  Fact 0.2: The text mentions alkaline earth metals.
  Fact 0.3: The article's grouping places lanthanum (La) and actinium (Ac) in group 3.
  Fact 0.4: The article says placing La and Ac in group 3 is the most common form.
  Fact 0.5: Scandium (Sc) has atomic number 21 and is a transition metal.
  Fact 0.6: Yttrium (Y) has atomic number 39, is in period 5, and is a transition metal.
  Fact 0.7: Lanthanum (La) has atomic number 57, is in period 6, and is a lanthanide.
  Fact 0.8: Actinium (Ac) has atomic number 89, is in period 7, and is an actinide.
  Fact 0.9: Whether lutetium (Lu) and lawrencium (Lr), in periods 6 and 7, are in group 3 is disputed.
  Fact 0.10: For other groupings, the article refers readers to group 3 borders.
  Fact 0.11: The scandium group has CAS group number IIIB (US pattern A-B-A).
  Fact 0.12: The scandium group has old IUPAC number IIIA (Europe pattern A-B).
  Fact 0.13: The article has a legend distinguishing primordial elements and synthetic elements.
  Fact 0.14: The article has a legend for atomic number colors, where black means solid.

Retrieved items:
<item 1>
Group 3 element
Lanthanum and actinium are sometimes considered the remaining members of group 3 . In their most commonly encountered tripositive ion forms , these elements do
not possess any partially filled f - orbitals , thus continuing the scandium -- yttrium -- lanthanum -- actinium trend , in which all the elements have
relationship similar to that of elements of the calcium -- strontium -- barium -- radium series , the elements ' left neighbors in s - block . However ,
different behavior is observed in other d - block groups , especially in group 4 , in which zirconium , hafnium and rutherfordium share similar chemical
properties lacking a clear trend . It has however been argued that this is irrelevant because the principle of increasing basicity down the table is more
fundamental , and because the behavior of the group 3 elements is more similar to their s - block neighbors than their d - block neighbors . In other tables ,
lutetium and lawrencium are classified as the remaining members of group 3 . In these tables , lutetium and lawrencium end ( or sometimes succeed ) the
lanthanide and actinide series , respectively .
</item 1>

<item 2>
Group 3 element
Three group 3 elements occur naturally , scandium , yttrium , and either lanthanum or lutetium . Lanthanum continues the trend started by two lighter members in
general chemical behavior , while lutetium behaves more similarly to yttrium . While the choice of lutetium would be in accordance with the trend for period 6
transition metals to behave more similarly to their upper periodic table neighbors , the choice of lanthanum is in accordance with the trends in the s - block ,
which the group 3 elements are chemically more similar to . They all are silvery - white metals under standard conditions . The fourth element , either actinium
or lawrencium , has only radioactive isotopes . Actinium , which occurs only in trace amounts , continues the trend in chemical behavior for metals that form
tripositive ions with a noble gas configuration ; synthetic lawrencium is calculated and partially shown to be more similar to lutetium and yttrium . So far ,
no experiments have been conducted to synthesize any element that could be the next group 3 element .
</item 2>

<item 3>
Group 3 element
Characteristics ( edit ) Chemical ( edit ) Electron configurations of the group 3 elements Z Element Electron configuration 21 scandium 2 , 8 , 9 , 2 39 yttrium
2 , 8 , 18 , 9 , 2 57 lanthanum 2 , 8 , 18 , 18 , 9 , 2 89 actinium 2 , 8 , 18 , 32 , 18 , 9 , 2 Like other groups , the members of this family show patterns in
their electron configurations , especially the outermost shells , resulting in trends in chemical behavior . However , lawrencium is an exception , since its
last electron is transferred to the 7p subshell due to relativistic effects . Most of the chemistry has been observed only for the first three members of the
group ; chemical properties of both actinium and especially lawrencium are not well - characterized . The remaining elements of the group ( scandium , yttrium ,
lutetium ) are reactive metals with high melting points ( 1541 ° C , 1526 ° C , 1652 ° C respectively ) .
</item 3>

<item 4>
Group 3 element
Since the f - shell is nominally full in the ground state electron configuration for both of these metals , they behave most similarly to other period 6 and
period 7 transition metals compared to the other lanthanides and actinides , and thus logically exhibit properties similar to those of scandium and yttrium .
However , this resemblance in not unique to lutetium and lawrencium , but is common among all the late lanthanides and actinides . Some tables , including the
one published by IUPAC refer to all lanthanides and actinides as being in group 3 : 30 lanthanide and actinide elements together with scandium and yttrium .
Lanthanides , as electropositive trivalent metals , all have a closely related chemistry , and all show many similarities to scandium and yttrium , but they
also show additional properties characteristic of their partially filled f - orbitals which are not common to scandium and yttrium .
</item 4>

<item 5>
Group 3 element
element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium Uranium Neptunium Plutonium Americium Curium Berkelium
Californium Einsteinium Fermium Mendelevium Nobelium Lawrencium Rutherfordium Dubnium Seaborgium Bohrium Hassium Meitnerium Darmstadtium Roentgenium Copernicium
Nihonium Flerovium Moscovium Livermorium Tennessine Oganesson alkaline earth metals ← → group 4 IUPAC group number Name by element scandium group CAS group
number ( US , pattern A-B-A ) IIIB old IUPAC number ( Europe , pattern A-B ) IIIA ↓ Period Scandium ( Sc ) 21 Transition metal 5 Yttrium ( Y ) 39 Transition
metal 6 Lanthanum ( La * ) 57 Lanthanide 7 Actinium ( Ac * ) 89 Actinide * Whether the elements lutetium ( Lu ) and lawrencium ( Lr ) , in period 6 and 7 , are
in group 3 is disputed .
</item 5>

<item 6>
Group 3 element
Scandium and yttrium are always classified as group 3 elements , but it is controversial which elements should follow them in group 3 , lanthanum and actinium
or lutetium and lawrencium . Scerri has proposed a resolution to this debate on the basis of moving to a 32 - column table and consideration of which option
results in a continuous sequence of atomic number increase . He thereby finds that group 3 should consist of Sc , Y , Lu , Lr . The current IUPAC definition of
the term `` lanthanoid '' includes fifteen elements including both lanthanum and lutetium , and that of `` transition element '' applies to lanthanum and
actinium , as well as lutetium but not lawrencium , since it does not correctly follow the Aufbau principle . Normally , the 103rd electron would enter the d -
subshell , but quantum mechanical research has found that the configuration is actually ( Rn ) 7s 5f 7p due to relativistic effects . IUPAC thus has not
recommended a specific format for the in - line - f - block periodic table , leaving the dispute open .
</item 6>

<item 7>
Group 3 element
( 3d'4s2 ) Scandium and its analogous are the first d - elements of thair period i.e. they are the first whose d - subs - hell of the penultimate shell being to
be filled the presency of just one electron in the d - state accounts for the stabiliry oxidation state of III in scandium and its analogous . the stable
co-ordonationv number increases in the transition from scandium to yttrium and References ( edit ) Jump up ^ van der Krogt , Peter . `` 39 Yttrium --
Elementymology & Elements Multidict '' . Elements.vanderkrogt.net . Retrieved 2008 - 08 - 06 . Jump up ^ Emsley 2001 , p. 496 Jump up ^ Gadolin , Johan ( 1794 )
. `` Undersökning af en svart tung Stenart ifrån Ytterby Stenbrott i Roslagen '' . Kongl . Vetenskaps Academiens Nya Handlingar ( in Swedish ) . 15 : 137 -- 155
.
</item 7>

<item 8>
Group 3 element
ISBN 0 - 19 - 850341 - 5 . Links to related articles ( edit ) ( hide ) Periodic table ( Large cells ) 5 6 7 8 9 10 11 12 13 14 15 16 17 18 He Li Be O Ne Na Mg
Al Si Cl Ar Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr 5 Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te Xe 6 Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm
Yb Lu Hf Ta Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn 7 Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og Alkali metal
Alkaline earth metal Lanthanide Actinide Transition metal Post - ​ transition metal Metalloid Reactive nonmetal Noble gas Unknown chemical properties Periodic
table Periodic table forms Standard 18 - column 18 - column ,
</item 8>

<item 9>
Group 3 element
So far , no experiments were conducted to synthesize any element that could be the next group 3 element ; if lutetium and lawrencium are considered to be group
3 elements , then the next element in the group should be element 153 , unpenttrium ( Upt ) . However , after element 120 , filling electronic configurations
stops obeying Aufbau principle . According to the principle , unpenttrium should have an electronic configuration of ( Og ) 8s 5g 6f 7d and filling the 5g -
subshell should be stopped at element 138 . However , the 7d - orbitals are calculated to start being filled on element 137 , while the 5g - subshell closes
only at element 144 , after filling of 7d - subshell begins . Therefore , it is hard to calculate which element should be the next group 3 element .
Calculations suggest that unpentpentium ( Upp , element 155 ) could also be the next group 3 element .
</item 9>

<item 10>
Group 3 element
Group 3 element - wikipedia Group 3 element Jump to : navigation , search For the other group formerly named Group III ( boron group ) , see Group 13 element .
Group 3 in the periodic table Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium Silicon Phosphorus Sulfur
Chlorine Argon Potassium Calcium Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton
Rubidium Strontium Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium Rhodium Palladium Silver Cadmium Indium Tin Antimony Tellurium Iodine Xenon Caesium
Barium Lanthanum Cerium Praseodymium Neodymium Promethium Samarium Europium Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium Lutetium Hafnium
Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury ( element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium
</item 10>

<item 11>
Group 3 element
Jump up ^ If lutetium and lawrencium are included instead , the table ends with the following lines : Electron configurations of the group 3 elements Z Element
Electron configuration 71 lutetium 2 , 8 , 18 , 32 , 9 , 2 103 lawrencium 2 , 8 , 18 , 32 , 32 , 8 , 3 Jump up ^ If lutetium and lawrencium are included instead
, the table ends with the following lines ( the data for lawrencium is approximate ) : Properties of the group 3 elements Name Lutetium Lawrencium Melting point
1925 K , 1652 ° C ? 1900 K , ? 1627 ° C Boiling point 3675 K , 3402 ° C ? Density 9.84 g cm ? 16 g cm Appearance silver gray ? Atomic radius 174 pm ? Source :
Lide , D.R. , ed. ( 2003 ) . CRC Handbook of Chemistry and Physics ( 84th ed . ) . Boca Raton , FL : CRC Press .
</item 11>

<item 12>
Group 3 element
^ Jump up to : Barbalace , Kenneth . `` Periodic Table of Elements '' . Environmental Chemistry.com . Retrieved 2007 - 04 - 14 . Jump up ^ `` WebElements
Periodic Table of the Elements '' . Webelements.com . Retrieved 2010 - 04 - 03 . Jump up ^ `` Periodic Table of the Elements '' . International Union of Pure
and Applied Chemistry ( IUPAC ) . Retrieved 2010 - 04 - 03 . ^ Jump up to : `` Visual Elements '' . Royal Society of Chemistry . Retrieved 4 July 2011 . Jump up
^ Dolg , Michael . `` Lanthanides and Actinides '' ( PDF ) . Max - Planck - Institut für Physik komplexer Systeme , Dresden , Germany . CLA01 . Retrieved 4 July
2011 . Jump up ^ IUPAC ( 2015 ) . `` The constitution of group 3 of the periodic table '' . Retrieved 2016 - 11 - 10 . Jump up ^ Greenwood , N.N.
</item 12>

<item 13>
Group 3 element
Very little is known about lawrencium , and none of its physical properties have been confirmed . Properties of the group 3 elements Name Scandium Yttrium
Lanthanum Actinium Melting point 1814 K , 1541 ° C 1799 K , 1526 ° C 1193 K , 920 ° C 1323 K , 1050 ° C Boiling point 3109 K , 2836 ° C 3609 K , 3336 ° C 3737 K
, 3464 ° C 3471 K , 3198 ° C Density 2.99 g cm 4.47 g cm 6.162 g cm 10 g cm Appearance silver metallic silver white gray silvery Atomic radius 162 pm 180 pm 187
pm 215 pm Composition of group 3 ( edit ) It is disputed whether lanthanum and actinium should be included in group 3 , rather than lutetium and lawrencium .
Other d - block groups are composed of four transition metals , and group 3 is sometimes considered to follow suit .
</item 13>

<item 14>
Group 3 element
in period 6 and 7 , are in group 3 is disputed . The grouping used in this article places La and Ac in group 3 , which is the most common form . For other
groupings , see group 3 borders . Legend primordial element synthetic element Atomic number color : black = solid Group 3 is a group of elements in the periodic
table . This group , like other d - block groups , should contain four elements , but it is not agreed what elements belong in the group . Scandium ( Sc ) and
yttrium ( Y ) are always included , but the other two spaces are usually occupied by lanthanum ( La ) and actinium ( Ac ) , or by lutetium ( Lu ) and lawrencium
( Lr ) ; less frequently , it is considered the group should be expanded to 32 elements ( with all the lanthanides and actinides included ) or contracted to
contain only scandium and yttrium . When the group is understood to contain all of the lanthanides , its trivial name is the rare - earth metals .
</item 14>

<item 15>
Group 3 element
elements Transactinide elements Major actinides Minor actinides Elements Lists By : Abundance ( in humans ) Atomic properties Nuclear stability Production
Symbol Properties Atomic weight Crystal structure Electron affinity Electron configuration Electronegativity Allen Pauling Goldschmidt classification Maximum
valence Data pages Abundance Atomic radius Boiling point Critical point Density Elasticity Electrical resistivity Electron affinity Electron configuration
Electronegativity Hardness Heat capacity Heat of fusion Heat of vaporization Ionization energy Melting point Oxidation state Speed of sound Thermal conductivity
Thermal expansion coefficient Vapor pressure History Element discoveries Mendeleev 's predictions Naming Etymology controversies places scientists in East Asia
See also IUPAC nomenclature systematic element name Trivial name Dmitri Mendeleev Book Chemistry Portal Group 3 elements Scandium Sc Atomic Number : 21 Atomic
Weight : 44.955912 Melting Point : 1812 K Boiling Point : 3109 K Specific mass : 2.989 g / cm Electronegativity : 1.36 Yttrium Y Atomic Number : 39 Atomic
Weight : 88.90585 Melting Point : 1799 K Boiling Point : 3609 K Specific mass : 4.
</item 15>

<item 16>
Group 3 element
If lanthanum and actinium are considered group 3 elements , then element 121 , unbiunium ( Ubu ) , should be the fifth group 3 element . The element is
calculated have electronic configuration of ( Og ) 8s 8p , which is not associated with transition metals , without having a partially filled d - subshell . No
experiments have been performed to create unpenttrium , unbiunium or any element that could be considered the next group 3 element ; however , unbiunium is the
element with the lowest atomic number that has not been tried to be created and thus has chances to be , while unpenttrium , unpentpentium or any other element
considered if preceded by lawrencium is very unlikely to be created due to drip instabilities that imply that the periodic table ends soon after the island of
stability at unbihexium .
</item 16>

<item 17>
Group 3 element
Exclusion of all elements is based on properties of earlier actinides , which show a much wider variety of chemistry ( for instance , in range of oxidation
states ) within their series than the lanthanides , and comparisons to scandium and yttrium are even less useful . However , these elements are destabilized ,
and if they were stabilized to more closely match chemistry laws , they would be similar to lanthanides as well . Also , the later actinides from californium
onwards behave more like the corresponding lanthanides , with only the valence + 3 ( and sometimes + 2 ) shown . In 2015 , IUPAC initiated a project to decide
... group 3 of the periodic table as consisting either of the elements Sc , Y , Lu and Lr , or the elements Sc , Y , La and Ac . -- IUPAC , The project is led
by Eric Scerri . Apparently , group 3 comprising 32 elements ( as older periodic tables show ) is not considered . The La and Ac variant remains the most common
in the literature , despite some calls for a change to the Lu and Lr variant .
</item 17>

<item 18>
Group 3 element
Group 3 elements are mined only as a byproduct from the extraction of other elements . The metallic elements are extremely rare ; the production of metallic
yttrium is about a few tonnes , and that of scandium is in the order of 10 kg per year ; production of lutetium is not calculated , but it is certainly small .
The elements , after purification from other rare - earth metals , are isolated as oxides ; the oxides are converted to fluorides during reactions with
hydrofluoric acid . The resulting fluorides are reduced with alkaline earth metals or alloys of the metals ; metallic calcium is used most frequently . For
example : Sc O + 3 HF → 2 ScF + 3 H O 2 ScF + 3 Ca → 3 CaF + 2 Sc Biological Chemistry ( edit ) Group 3 elements are generally hard metals with low aqueous
solubility , and have low availability to the biosphere . No group 3 element has any documented biological role in living organisms . The radioactivity of the
actinides generally makes them highly toxic to living cells , causing radiation poisoning .
</item 18>

<item 19>
Group 3 element
469 g / cm Electronegativity : 1.22 Lanthanum La Atomic Number : 57 Atomic Weight : 138.90547 Melting Point : 1193 K Boiling Point : 3737 K Specific mass :
6.145 g / cm Electronegativity : 1.1 Actinium Ac Atomic Number : 89 Atomic Weight : ( 227 ) Melting Point : 1323 K Boiling Point : 3471 K Specific mass : 10.07
g / cm Electronegativity : 1.1 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Group_3_element&oldid=835176215 '' Categories : Groups ( periodic
table ) Hidden categories : CS1 Swedish - language sources ( sv ) CS1 German - language sources ( de ) CS1 French - language sources ( fr ) CS1 Russian -
language sources ( ru ) CS1 Norwegian - language sources ( no ) Good articles All articles with unsourced statements Articles with unsourced statements from
March 2012 Talk Contents About Wikipedia Afrikaans Aragonés Asturianu Azərbaycanca বাংলা
</item 19>

<item 20>
Group 3 element
In terms of chemical behaviour , and trends going down group 3 for properties such as melting point , electronegativity and ionic radius , scandium , yttrium ,
lanthanum and actinium are similar to their group 1 -- 2 counterparts . In this variant , the number of f electrons in the most common ( trivalent ) ions of the
f - block elements consistently matches their position in the f - block . For example , the f - electron counts for the trivalent ions of the first three f -
block elements are Ce 1 , Pr 2 and Nd 3 . Occurrence ( edit ) Scandium , yttrium , lanthanum , and lutetium tend to occur together with the other lanthanides (
except promethium ) in the Earth 's crust , and are often harder to extract from their ores .
</item 20>
=== END ITEM id=ab1e803244793d06 ===

=== ITEM id=d63f63e1bf36d527 ===
Gold sentences and facts:
Sentence 0: The nineteenth season of Law & Order : Special Victims Unit premiered on September 27 , 2017 .
  Fact 0.0: The nineteenth season of Law & Order: Special Victims Unit premiered.
  Fact 0.1: The nineteenth season of Law & Order: Special Victims Unit premiered on September 27, 2017.

Retrieved items:
<item 1>
Law & Order: Special Victims Unit (season 19)
Missing or empty title = ( help ) ( hide ) Law & Order : Special Victims Unit Characters Detectives Elliot Stabler Olivia Benson John Munch Monique Jeffries Fin
Tutuola Chester Lake Nick Amaro Amanda Rollins Dominick Carisi Jr . Commanding officers Donald Cragen Olivia Benson Assistant District Attorneys Alexandra Cabot
Casey Novak Kim Greylek Rafael Barba Doctors George Huang Melinda Warner Other characters Barry Moredock Brian Cassidy Elizabeth Donnelly Michael Cutter Sonya
Paxton Jack McCoy Seasons Episodes Season 1 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 Notable episodes `` Payback '' `` 911 '' `` Authority '' `` Cold '' ``
Zebras '' `` Behave '' `` Smoked '' `` Scorched Earth '' `` Justice Denied '' `` Father Dearest '' `` Rhodium Nights '' `` Lost Reputation '' `` Above Suspicion
'' `` Acceptable Loss '' `` Manhattan Vigil '' `` Comic Perversion '' `` Glasgowman 's Wrath '' `` Chicago Crossover '' See also Cast members Awards and
nominations Law & Order franchise Retrieved from `` https://en.
</item 1>

<item 2>
Law & Order: Special Victims Unit
The first episode , `` Payback '' , premiered on NBC on September 20 , 1999 . Executive producers ( edit ) Executive producer Neal Baer left Law & Order : SVU
as showrunner at the end of season twelve , after eleven years ( seasons 2 -- 12 ) on the show , in order to sign a three - year deal with CBS Studios . Baer
was replaced by former Law & Order : Criminal Intent showrunner Warren Leight . In March 2015 , it was announced that Warren Leight signed a three - year deal
with Sony Pictures Television , that will allow him to work on SVU one more season , its seventeenth . Leight joined the show in season thirteen . It was
announced on March 10 , 2016 that original Law & Order veteran producer Rick Eid would take Leight 's place as showrunner starting in season 18 . Creator Dick
Wolf commented to The Hollywood Reporter , `` I 'm extremely pleased that Rick had decided to rejoin the family and hope that he will be here for years to come
. ''
</item 2>

<item 3>
Law & Order: Special Victims Unit
1999 ( 1999 - 09 - 20 ) -- present Chronology Related shows Law & Order franchise External links Website Law & Order : Special Victims Unit ( often abbreviated
to Law & Order : SVU or just SVU ) is an American police procedural , legal , crime drama television series set in New York City , where it is also primarily
produced . In the style of the original Law & Order , episodes are often `` ripped from the headlines '' or loosely based on real crimes that have received
media attention . Created by Dick Wolf , the series premiered on NBC on September 20 , 1999 , as the second series in Wolf 's successful Law & Order franchise .
Law & Order : Special Victims Unit has been nominated for and won numerous awards , including the 2006 Emmy for Outstanding Lead Actress in a Drama Series for
Mariska Hargitay , the first , and to date only , Emmy to be received by a regular on any Law & Order series . It is the current longest running scripted
non-animated U.S.
</item 3>

<item 4>
Law & Order: Special Victims Unit (season 19)
Variety.com . Retrieved August 5 , 2017 . Jump up ^ Martin , Julie ( 2017 - 07 - 19 ) . `` # SVU19 # Day1 # InGoodHandspic.twitter.com/gJLjS7mjHh '' . @
JulieMartinSVU . Retrieved 2017 - 08 - 21 . ^ Jump up to : Stanhope , Kate ( August 30 , 2017 ) . `` ' Law & Order : SVU ' Season 19 to Tackle Charlottesville
Riots , Charlie Gard Case '' . The Hollywood Reporter . Retrieved August 31 , 2017 . Jump up ^ `` Fall TV Spoilers 2017 : Scoop on 35 + Returning Favorites '' .
TV Line . September 8 , 2017 . Retrieved September 9 , 2017 . Jump up ^ Harnick , Christopher ( October 4 , 2017 ) . `` Finally ! The Law and Order : SVU Change
Everyone -- Including Kelli Giddish -- Has Been Waiting For '' . E !
</item 4>

<item 5>
Law & Order: Special Victims Unit
`` ' Law & Order : SVU ' Leaves New Jersey Over Nixed Tax Credit & May Move Into ' L&O ' Set '' . Deadline . Mail.com Media . Retrieved June 25 , 2010 . Jump up
^ Mitovich , Matt . `` Fall TV : NBC Announces Premiere Dates '' . TV Guide . Retrieved June 25 , 2009 . Jump up ^ Hibberd , James ( January 10 , 2010 ) . ``
NBC firms up post - ' Leno ' schedule '' . The Hollywood Reporter . Archived from the original on January 23 , 2010 . Retrieved January 22 , 2010 . Jump up ^ ``
Breaking News -- NBC Announces Updated Fall Schedule Premieres '' . The Futon Critic . July 30 , 2010 . Retrieved June 17 , 2012 . Jump up ^ Stanhope , Kate (
January 18 , 2011 ) . `` NBC Benches Law & Order : Los Angeles Following Cast Shake - Up '' . TV Guide . Retrieved June 17 , 2012 .
</item 5>

<item 6>
Law & Order: Special Victims Unit
ET , where it stayed until the twelfth season . In the 12th season , SVU moved back to 9 : 00 p.m. to lead in the newest Law & Order spinoff , Law & Order : LA
, until it was pulled from the network in January 2011 to be retooled . SVU moved back to 10 : 00 p.m. on January 12 , 2011 , until the end of the 13th season .
With season 14 , SVU moved back to 9 : 00 p.m. after a two - hour season premiere event on September 26 , 2012 , a position the show has held since . Russian
adaptation ( edit ) In 2007 , the Russian production company Studio 2B purchased the rights to create an adaptation of Law & Order : Special Victims Unit for
Russian television . Titled Закон и порядок : отдел оперативных расследований ( Law & Order : Division of Field Investigation ) , the series stars Alisa Bogart
as Major Olga Bobrova .
</item 6>

<item 7>
Law & Order: Special Victims Unit
Gillian Hardwicke served as the SVU ADA during season twelve . In season thirteen , both Cabot and Novak returned as ADAs and since the beginning of season
fourteen , ADA Rafael Barba has been SVU 's prosecutor . In season 13 other big changes happened when Stabler left in the season twelve finale . Detectives Nick
Amaro and Amanda Rollins joined the team filling the void left by Stabler . Amaro brings empathy to his cases while dealing with a stressful home life , whilst
Rollins ' dogged persistence and instincts help her close cases , but her secrets could derail her career . In the current seasons the Manhattan SVU is now run
by Lieutenant Olivia Benson . Episodes ( edit ) Main article : List of Law & Order : Special Victims Unit episodes Law & Order : Special Victims Unit has
concluded its eighteenth season and has started its nineteenth season . Each season has aired on NBC and consists of 19 to 25 episodes , each lasting
approximately forty minutes ( sixty minutes including commercials ) . Season Episodes Originally aired Nielsen ratings First aired Last aired Rank Rating 22
September 20 ,
</item 7>

<item 8>
Law & Order: Special Victims Unit
During post-production of season 18 , following the announcement that SVU was renewed for a nineteenth season , it was revealed that Rick Eid departed the
series . He will be taking over another Dick Wolf / NBC series . Chicago P.D. It was announced on May 25 , 2017 that original Law & Order and Law & Order :
Criminal Intent showrunner Michael S. Chernuchin would be reprising his role starting on season nineteen . Chernuchin was also co-creator and executive
producing showrunner of Chicago Justice , another Wolf - related show that was canceled by NBC at the end of the 2016 -- 17 TV season . Filming ( edit ) SVU
shooting on location in Central Park at night Many exterior scenes of Law & Order : Special Victims Unit are filmed on location in New York City , Wolf 's
hometown , throughout all five of New York City 's boroughs . As the NYPD encounters varied law enforcement challenges on a daily basis , the backdrop provides
the writers a supply of ideal locations from which to choose . Fort Lee , New Jersey served as the filming location for Detective Elliot Stabler 's residence in
Queens , New York .
</item 8>

<item 9>
Law & Order: Special Victims Unit
The show also briefly ran on Syfy in 2006 . International broadcast ( edit ) In Australia , Law & Order : SVU airs on Network Ten and Australia 's cable channel
Universal Channel ( formerly aired on TV1 which ceased to broadcast in December 2013 ) . In the UK `` Law & Order : SVU '' originally aired on the Hallmark
Channel ( which in 2012 became the Universal Channel ) with a terrestrial TV airing on Channel 5 in 2016 which then switched to Five USA . The UK is two and
half weeks behind the US . In Brazil , Law & Order : SVU also airs on Universal Channel , with weekdays episodes from past seasons and simultaneously , two
episodes after the original airing in the US . Law & Order : SVU is broadcast at 9.30 pm on Tuesdays on TV3 in New Zealand . Series 18 premiered on 11 April
2017 . References ( edit ) Notes ( edit ) Jump up ^ SVU Writers Room ( @ SVUWritersRoom ) ( 7 July 2016 ) . `` First cast read - through of # SVUSeason18 '' (
Tweet ) -- via Twitter .
</item 9>

<item 10>
Law & Order: Special Victims Unit (season 19)
Entertainment Tonight Online . Retrieved November 3 , 2017 . Jump up ^ Stanhope , Kate ( October 30 , 2017 ) . `` ' Law & Order : SVU ' Taps ' Big Love ' and '
Kingdom ' Alums for Special Episode ( Exclusive ) '' . The Hollywood Reporter . Retrieved November 6 , 2017 . Jump up ^ Stanhope , Kate ( September 20 , 2017 )
. `` Sam Waterston to Reprise ' Law & Order ' Role on ' SVU ' '' . The Hollywood Reporter . Retrieved September 21 , 2017 . Jump up ^ Abrams , Natalie (
November 2 , 2017 ) . `` Spoiler Room : Scoop on ' Timeless , ' ' Supergirl , ' ' SVU ' and more '' . Entertainment Weekly . Retrieved November 3 , 2017 . ^
Jump up to : Porter , Rick ( September 28 , 2017 ) . `` ' Survivor ' premiere adjusts up : Wednesday final ratings '' . TV by the Numbers .
</item 10>

<item 11>
Law & Order: Special Victims Unit
2017 ( 2017 - 09 - 27 ) TBA TBA TBA Reception ( edit ) U.S. television Ratings ( edit ) Law & Order : Special Victims Unit premiered on Monday , September 20 ,
1999 . After nine episodes , the show was moved to Friday nights , where it found its audience and following its first and second seasons became a Top 20 -
overall show , overcoming the `` Friday night death slot '' phenomenon . Beginning with the season five , the show aired on Tuesdays to compete with CBS '
Judging Amy and ABC 's NYPD Blue . In its later years , Law & Order : Special Victims Unit consistently outperformed Law & Order in the Nielsen ratings for
first run episodes until the latter 's cancellation in 2010 . In 2016 , a New York Times study of the 50 TV shows with the most Facebook Likes found that SVU 's
popularity was `` atypical : generally slightly more popular in rural areas and the Black Belt , but largely restricted to the eastern half of the country . It
's most popular in Albany , N.Y. ; least in Colorado and Utah '' .
</item 11>

<item 12>
Law & Order: Special Victims Unit
2012 ( 2012 - 09 - 26 ) May 22 , 2013 ( 2013 - 05 - 22 ) N / A N / A 15 24 September 25 , 2013 ( 2013 - 09 - 25 ) May 21 , 2014 ( 2014 - 05 - 21 ) N / A N / A
16 23 September 24 , 2014 ( 2014 - 09 - 24 ) May 20 , 2015 ( 2015 - 05 - 20 ) N / A N / A 17 23 September 23 , 2015 ( 2015 - 09 - 23 ) May 25 , 2016 ( 2016 - 05
- 25 ) N / A N / A 18 21 September 21 , 2016 ( 2016 - 09 - 21 ) May 24 , 2017 ( 2017 - 05 - 24 ) N / A N / A 19 24 September 27 ,
</item 12>

<item 13>
Law & Order: Special Victims Unit
On May 12 , 2017 , the series was renewed for a nineteenth season , which premiered on September 27 , 2017 . As of January 17 , 2018 , Law & Order : Special
Victims Unit has aired 421 original episodes . Contents ( hide ) 1 Production 1.1 History and development 1.1. 1 Executive producers 1.2 Filming 1.3 Broadcast
history 1.4 Russian adaptation 2 Casting 2.1 Salaries 3 Cast and characters 4 Series overview 5 Episodes 6 Reception 6.1 U.S. television ratings 6.2 Awards and
honors 7 Broadcast and streaming 7.1 Syndication 8 International broadcast 9 References 9.1 Notes 9.2 Bibliography 10 External links Production ( edit ) History
and development ( edit ) The idea for Law & Order : Special . Victims Unit originated with the 1986 `` preppie murder '' case of Robert Chambers , who strangled
Jennifer Levin , a woman he dated whom he later killed during what he claimed was consensual `` rough sex '' in Manhattan 's Central Park .
</item 13>

<item 14>
Law & Order: Special Victims Unit
Law & Order : Special Victims Unit - Wikipedia Law & Order : Special Victims Unit Jump to : navigation , search For the current season , see Law & Order :
Special Victims Unit ( season 19 ) . Law & Order : Special Victims Unit Also known as Law & Order : SVU SVU Genre Police procedural Legal drama Thriller Created
by Dick Wolf Starring Christopher Meloni Mariska Hargitay Richard Belzer Dann Florek Michelle Hurd Stephanie March Ice - T B.D. Wong Diane Neal Tamara Tunie
Adam Beach Michaela McManus Danny Pino Kelli Giddish Raúl Esparza Peter Scanavino Opening theme Theme of Law & Order : Special Victims Unit Composer ( s ) Mike
Post Country of origin United States Original language ( s ) English No. of seasons 19 No. of episodes 421 ( list of episodes ) Production Executive producer (
s ) Dick Wolf Robert Palm ( season 1 ) David J.
</item 14>

<item 15>
Law & Order: Special Victims Unit
TVLine . Retrieved July 5 , 2011 . Jump up ^ Bryant , Adam ( September 1 , 2011 ) . `` Law & Order : SVU 's New Boss on Meloni 's Exit , the New Detectives and
Rejuvenating the Show '' . TV Guide . Retrieved June 6 , 2012 . Jump up ^ Keck , William ( October 26 , 2011 ) . `` Gilbert Gottfried to Annoy SVU Cast '' . TV
Guide . Retrieved June 21 , 2012 . Jump up ^ Kimberly Roots ( August 8 , 2017 ) . `` Law & Order SVU : Philip Winchester to Bring Chicago Justice Role to NY ''
. TVLine . Retrieved August 12 , 2017 . Jump up ^ Laura Hurley ( August 11 , 2017 ) . `` Law & Order : SVU Season 19 Is Adding Brooke Shields For A Big Role ''
. CinemaBlend . Retrieved August 11 , 2017 . Jump up ^ Stephen Battaglio ( August 10 , 2010 ) .
</item 15>

<item 16>
Law & Order: Special Victims Unit
Served Law & Order : Criminal Intent Law & Order : Legacies Related series Homicide : Life on the Street ( 1993 -- 1999 ) New York Undercover ( 1994 -- 1998 )
Arrest & Trial ( 2000 -- 2001 ) Deadline ( 2000 -- 2001 ) Crime & Punishment ( 2002 -- 2004 ) Conviction ( 2006 ) In Plain Sight ( 2008 -- 2012 ) Chicago
franchise Chicago Fire ( 2012 -- present ) Chicago P.D. ( 2014 -- present ) Chicago Med ( 2015 -- present ) Chicago Justice ( 2017 ) Films Exiled : A Law &
Order Movie ( 1998 ) Homicide : The Movie ( 2000 ) Law & Order : Special Victims Unit Characters Detectives Elliot Stabler Olivia Benson John Munch Monique
Jeffries Fin Tutuola Chester Lake Nick Amaro Amanda Rollins Dominick Carisi Jr .
</item 16>

<item 17>
Law & Order: Special Victims Unit (season 19)
Law & Order : Special Victims Unit ( season 19 ) - wikipedia Law & Order : Special Victims Unit ( season 19 ) Jump to : navigation , search Law & Order :
Special Victims Unit ( season 19 ) Season 19 promotion cover Starring Mariska Hargitay Kelli Giddish Ice - T Peter Scanavino Raúl Esparza Country of origin
United States No. of episodes 9 Release Original network NBC Original release September 27 , 2017 ( 2017 - 09 - 27 ) -- present Season chronology ← Previous
Season 18 List of Law & Order : Special Victims Unit episodes The nineteenth season of Law & Order : Special Victims Unit premiered on September 27 , 2017 .
Michael Chernuchin , who had previously worked on Law & Order , Law & Order : Criminal Intent , and Chicago Justice took over from Rick Eid as showrunner . This
is also the first season since season twelve in 2010 - 2011 , that another Law & Order series -- Law & Order : True Crime - The Menendez Murders -- aired
alongside SVU on NBC .
</item 17>

<item 18>
Law & Order: Special Victims Unit
ET for the first nine episodes , from September 20 through November 29 , 1999 . It was then shifted to Friday nights at 10 p.m. ET on January 7 , 2000 , and
remained in that time slot through the end of season four on May 16 , 2003 . Beginning with the season five premiere on September 23 , 2003 , SVU moved to
Tuesday nights at 10 : 00 p.m. ET . NBC airs repeats on Saturday nights at varying times and previous episodes are shown on the USA Network on varying days in
marathon blocks With the season eleven premiere on September 23 , 2009 , the series vacated its Tuesday 10 p.m. ET slot because NBC began a prime - time
weeknight Jay Leno series . The new time slot became Wednesday nights at 9 : 00 p.m. ET on NBC , with CTV still airing SVU on Tuesdays at 10 : 00 in Canada .
After the 2010 Winter Olympics on March 3 , 2010 , the time slot for SVU changed again to Wednesdays at 10 p.m.
</item 18>

<item 19>
Law & Order: Special Victims Unit
Burke ( season 2 ) Neal Baer ( seasons 2 -- 12 ) Ted Kotcheff ( seasons 2 -- 13 ) Peter Jankowski ( season 2 -- present ) Warren Leight ( seasons 13 -- 17 )
Michael Smith ( season 14 ) Julie Martin ( seasons 14 -- present ) Jonathan Starch ( season 15 -- present ) Arthur W. Forney ( season 17 -- present ) Rick Eid (
season 18 ) Mariska Hargitay ( season 18 -- present ) Michael Chernuchin ( season 19 -- present ) Running time 40 -- 44 minutes Production company ( s ) Wolf
Films Studios USA ( 1999 -- 2002 ) Universal Television ( 2002 -- 04 , 2011 -- present ) NBC Universal Television Studio ( 2004 -- 07 ) Universal Media Studios
( 2007 -- 11 ) Distributor NBCUniversal Television Distribution Release Original network NBC Picture format NTSC ( 480i ) HDTV 1080i Original release September
20 ,
</item 19>

<item 20>
Law & Order: Special Victims Unit
Commanding officers Donald Cragen Olivia Benson Assistant District Attorneys Alexandra Cabot Casey Novak Kim Greylek Rafael Barba Doctors George Huang Melinda
Warner Other characters Barry Moredock Brian Cassidy Elizabeth Donnelly Michael Cutter Sonya Paxton Jack McCoy Seasons Episodes Season 1 5 6 7 8 9 10 11 12 13
14 15 16 17 18 19 Notable episodes `` Payback '' `` 911 '' `` Authority '' `` Cold '' `` Zebras '' `` Behave '' `` Smoked '' `` Scorched Earth '' `` Justice
Denied '' `` Father Dearest '' `` Rhodium Nights '' `` Lost Reputation '' `` Above Suspicion '' `` Acceptable Loss '' `` Manhattan Vigil '' `` Comic Perversion
'' `` Glasgowman 's Wrath '' `` Chicago Crossover '' See also Cast members Awards and nominations Law & Order franchise Chicago franchise Chicago Fire
Characters Matthew Casey Kelly Severide Episodes Season 1 5 6 Chicago P.D.
</item 20>
=== END ITEM id=d63f63e1bf36d527 ===

=== ITEM id=6dbf4fceea214cf9 ===
Gold sentences and facts:
Sentence 0:  In the category of pornographic websites, it was surpassed in the rankings by competitor sites xHamster, XVideos, and Pornhub, as well as the adult webcam site LiveJasmin.
  Fact 0.0: In the category of pornographic websites, this site was surpassed in the rankings by xHamster.
  Fact 0.1: In the category of pornographic websites, this site was surpassed in the rankings by XVideos.
  Fact 0.2: In the category of pornographic websites, this site was surpassed in the rankings by Pornhub.
  Fact 0.3: In the category of pornographic websites, this site was surpassed in the rankings by the adult webcam site LiveJasmin.
  Fact 0.4: xHamster, XVideos, and Pornhub are competitor sites.
Sentence 1: XVideos is the world's largest pornographic video sharing and viewing website.
  Fact 1.0: XVideos is the world's largest pornographic video sharing and viewing website.

Retrieved items:
<item 1>
SexIs
SexIs Magazine is a quarterly print publication and daily webzine devoted to sex and sexual culture, founded in 2008 by Web Merchants, parent company of sex toy
e-tailer EdenFantasys.com.

 The first print issue debuted in November 2009, distributed nationwide as an insert in "BUST magazine".

 The website publishes articles, columns, video presentations and news items daily.
</item 1>

<item 2>
National Museum of Poland
"National Museum of Poland" is the common name for several of the country's largest and most notable museums. Poland's National Museum comprises several
independent branches, each operating a number of smaller museums.

 The main branch is the National Museum in Kraków (Polish: "Muzeum Narodowe w Krakowie" ), established in 1879 with permanent collections consisting of several
hundred thousand items – kept in big part at the Main Building (along the 3 Maja St.), but also in the eight of its divisions around the city.
</item 2>

<item 3>
XY TV
It launched in December 2003 and distribution was limited to select cable companies.

 As of May 31, 2006, XY.tv has ceased operations, and is no longer broadcasting.

 It was wholly owned by American radio personality John Garabedian.
</item 3>

<item 4>
Colby Keller
Colby Keller (born October 18, 1980) is an American visual artist, blogger, and pornographic film actor.

 His career in porn film started in 2004 at Sean Cody and has since expanded to include such studios as Cocksure Men, Randy Blue, Titan Men, Falcon, CockyBoys
and Men.com.

 Keller has amassed a large fan base with both his films and his long-standing blog, "The Big Shoe Diaries".

 He has been nominated for a number of awards and in 2013, World of Wonder awarded him the WOWie Award for Best Blog.

 Keller is nominated for 8 2015 Grabby Awards.

 Keller has also appeared in the short, Zolushka, a queer retelling of Cinderella and the popular series Capitol Hill both by the cult filmmaker Wes Hurley.
</item 4>

<item 5>
Luxify
Luxify is a Hong Kong-based company, providing an online marketplace for new, vintage and pre-owned luxury goods.

 The company manages an online marketplace website in which members buy and sell a variety of luxury goods.

 It was Hong Kong's first online marketplace to buy and sell luxury goods The site has over 15 categories, including real estate, watches, jewelry, luxury cars,
yachts, aircraft, luxury handbags, art, collectibles, furniture, antiques and fine wines & spirits.

 As of March 2016, the website had over 22,000 listings from luxury dealers from all over the world, making a US$18.6 billion marketplace.

 Luxify also has offices in Singapore and London and local partners in Shanghai and Jakarta.
</item 5>

<item 6>
J. A. Baczewski
J. A. Baczewski was a Polish company most well known for its fine spirits such as vodka and gin.

 The factory, dating back to the late 18th century, was based in Lwów (Lviv) and until 1939 was one of two most popular Polish export goods.
</item 6>

<item 7>
VIVmag
VIVmag is one of the earliest exclusively digital, interactive women's lifestyle magazines.

 Launched in 2006 and backed by Canadian industrialist David Harrison Gilmour (the founder of FIJI Water LLC), the bimonthly magazine is distributed by Zinio
Systems, Inc.

 The first issue appeared in January-February 2007.

 There is no print version.

 The paperless title can be viewed in most browsers or downloaded to your computer and read via the Zinio Reader.

 The magazine is based in Thousand Oaks, California.
</item 7>

<item 8>
18 Doughty Street
18 Doughty Street was a British political Internet-based broadcaster that hosted a webcast as its chief product.

 It began broadcasting at 18:55 on 10 October 2006, from its studio at 18 Doughty Street in the Bloomsbury area of London, and ceased broadcasting at 23:00 on
Thursday 8 November 2007.

 It claimed to be Britain's first Internet-based TV station.
</item 8>

<item 9>
Fliper
Fliper is a Polish rock and punk rock band founded in Kielce in 1998.

 Fliper surprised local scene with catchy songs, ironic and funny lyrics and most of all funny image.

 The band has received many compliments as well as criticism after performing in the clothes of a priest, a nun and a Ku Klux Klan member (in green colour to
stay away from the ideology of the organisation) during one of the first concerts.

 Fliper was also popular for using a rubber doll during their concerts at the beginning of their career.

 Fliper became more popular in 2002 when they released their debut album "Wypas" and MTV Polska, VIVA Polska and other music TV stations begun to air Fliper’s
first videoclip “Kocham Cię i Kocham”, which was also the first single promoting the album.

 The third single from the album, which was a parody of the popular talent TV show Idol series, has encountered a big interest due to this fact.

 Fliper has given several hundred concerts around the country so far.
</item 9>

<item 10>
E-Z Polish Factory
The E-Z Polish Factory is a building designed by Frank Lloyd Wright and is located in Chicago, Illinois, United States.

 Built in 1905, the E-Z Polish Company made polish for shoes and stoves.

 It now serves as practice space for local bands and artists.
</item 10>

<item 11>
YouPorn
YouPorn is a free pornographic video sharing website and one of the 100 most accessed websites in the world.

 Since launching in August 2006, it grew to become the most popular pornographic website on the internet, and, in November 2007, it was reported to be the
largest free pornographic website as well.

 As of February 2013, it was the 83rd most popular website overall and the fifth most popular pornographic website.

 In the category of pornographic websites, it was surpassed in the rankings by competitor sites xHamster, XVideos, and Pornhub, as well as the adult webcam site
LiveJasmin.
</item 11>

<item 12>
Optimus S.A.
Optimus S.A. was a Polish company specializing in assembly of PCs, fiscal systems, and providing complex IT solutions for companies.In the 1990s Optimus was one
of the leaders of the Polish computer market.
</item 12>

<item 13>
Musicfilmweb
MusicFilmWeb is a website that hosts music documentaries, concert films and similar content.

 The site also publishes music film news and conducts interviews with artists and directors.

 It has a music film database consisting of more than 700 music docs and streams select music documentaries.
</item 13>

<item 14>
XVideos
XVideos is the world's largest pornographic video sharing and viewing website.

 It's registered to the Polish company, WGCZ Holding.

 Alexa ranks it as the 50th most visited website in the world.
</item 14>

<item 15>
Kross SA
Kross is a Polish company within the sports industry that makes bicycles and bicycle frames.

 The company is currently the largest in Poland manufacturing bicycles sold in the Polish market.

 In 2005 the company sold almost 800,000 products, half of which were exported to 35 countries, 30 of which are in Europe.
</item 15>

<item 16>
Pioneer Pekao Investments
Pioneer Pekao is a Polish company managing several investment funds in Poland.

 It is the biggest and first investment funds manager on the Polish market.
</item 16>

<item 17>
Wengie
Her YouTube channel also recently got awarded with "Best Channel" as well as "Overall Winner" for the Australian Online Video Awards.
</item 17>

<item 18>
Pravda.ru
Pravda.ru (formerly Pravda Online) is a Russian internet news website established in 1999 and owned by Pravda.ru Holding (headed by Vadim Gorshenin).
</item 18>

<item 19>
XHamster
xHamster is a pornographic media and social networking site headquartered in Limassol, Cyprus.

 xHamster serves user-submitted pornographic videos, webcam models, pornographic photographs, and erotic literature, and incorporates social networking
features.

 xHamster was founded in 2007.

 With more than 10 million members, it is the third most popular pornography website on the Internet after XVideos and Pornhub.
</item 19>

<item 20>
Piątkowo transmitter
The Piątkowo transmitter (Polish designation: SLR Piątkowo) is a facility for directional radio and broadcasting of local FM and TV programmes at Piątkowo, a
northern residential district of the Polish city of Poznań.

 The Piątkowo transmitter, which is situated at and property of the Polish company Emitel, consists of two towers of different height and construction type.
</item 20>
=== END ITEM id=6dbf4fceea214cf9 ===
