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

This file has 3 items.

=== ITEM id=f0ae60226f079987 ===
Gold sentences and facts:
Sentence 0: In the light - dependent reactions ( mainly three vital reaction steps : ( I ) Hill and Bendall 's Z - scheme of cyclic and non-cyclic reactions , ( II ) Mitchell 's chemi - osmosis for ATP synthesis and ( III ) Dolai 's S - state diagrams in water - splitting ) , one molecule of the pigment chlorophyll absorbs one photon and loses one electron . This electron is passed to a modified form of chlorophyll called pheophytin , which passes the electron to a quinone molecule , starting the flow of electrons down an electron transport chain that leads to the ultimate reduction of NADP to NADPH . In addition , this creates a proton gradient ( energy gradient ) across the chloroplast membrane , which is used by ATP synthase in the synthesis of ATP . The chlorophyll molecule ultimately regains the electron it lost when a water molecule is split in a process called photolysis , which releases a dioxygen ( O ) molecule as a waste product .
  Fact 0.0: The light-dependent reactions have three vital reaction steps.
  Fact 0.1: Step I of the light-dependent reactions is Hill and Bendall's Z-scheme of cyclic and non-cyclic reactions.
  Fact 0.2: Step II of the light-dependent reactions is Mitchell's chemi-osmosis for ATP synthesis.
  Fact 0.3: Step III of the light-dependent reactions is Dolai's S-state diagrams in water-splitting.
  Fact 0.4: In the light-dependent reactions, one molecule of the pigment chlorophyll absorbs one photon.
  Fact 0.5: In the light-dependent reactions, one molecule of chlorophyll loses one electron.
  Fact 0.6: The lost electron is passed to a modified form of chlorophyll called pheophytin.
  Fact 0.7: Pheophytin passes the electron to a quinone molecule.
  Fact 0.8: This starts the flow of electrons down an electron transport chain.
  Fact 0.9: The electron transport chain leads to the ultimate reduction of NADP to NADPH.
  Fact 0.10: The electron flow creates a proton gradient (energy gradient) across the chloroplast membrane.
  Fact 0.11: ATP synthase uses the proton gradient in the synthesis of ATP.
  Fact 0.12: The chlorophyll molecule ultimately regains the electron it lost.
  Fact 0.13: The electron is regained when a water molecule is split in a process called photolysis.
  Fact 0.14: Photolysis releases a dioxygen (O) molecule as a waste product.
Sentence 1: Although photosynthesis is performed differently by different species , the process always begins when energy from light is absorbed by proteins called reaction centres that contain green chlorophyll pigments . In plants , these proteins are held inside organelles called chloroplasts , which are most abundant in leaf cells , while in bacteria they are embedded in the plasma membrane . In these light - dependent reactions , some energy is used to strip electrons from suitable substances , such as water , producing oxygen gas . The hydrogen freed by the splitting of water is used in the creation of two further compounds that act as an immediate energy storage means : reduced nicotinamide adenine dinucleotide phosphate ( NADPH ) and adenosine triphosphate ( ATP ) , the `` energy currency '' of cells .
  Fact 1.0: Photosynthesis is performed differently by different species.
  Fact 1.1: Photosynthesis always begins when energy from light is absorbed by proteins called reaction centres.
  Fact 1.2: Reaction centres are proteins that contain green chlorophyll pigments.
  Fact 1.3: In plants, reaction centres are held inside organelles called chloroplasts.
  Fact 1.4: Chloroplasts are most abundant in leaf cells.
  Fact 1.5: In bacteria, reaction centres are embedded in the plasma membrane.
  Fact 1.6: In the light-dependent reactions, some energy is used to strip electrons from suitable substances, such as water.
  Fact 1.7: The light-dependent reactions produce oxygen gas.
  Fact 1.8: The hydrogen freed by splitting water is used in the creation of two further compounds.
  Fact 1.9: The two compounds act as an immediate energy storage means.
  Fact 1.10: The two compounds are reduced nicotinamide adenine dinucleotide phosphate (NADPH) and adenosine triphosphate (ATP).
  Fact 1.11: ATP is the energy currency of cells.
Sentence 2: Photosynthesis occurs in two stages . In the first stage , light - dependent reactions or light reactions capture the energy of light and use it to make the energy - storage molecules ATP and NADPH . During the second stage , the light - independent reactions use these products to capture and reduce carbon dioxide .
  Fact 2.0: Photosynthesis occurs in two stages.
  Fact 2.1: In the first stage, light-dependent reactions (light reactions) capture the energy of light.
  Fact 2.2: In the first stage, the light-dependent reactions use the captured energy to make the energy-storage molecules ATP and NADPH.
  Fact 2.3: During the second stage, the light-independent reactions use ATP and NADPH.
  Fact 2.4: In the second stage, the light-independent reactions capture and reduce carbon dioxide.

Retrieved items:
<item 1>
Photosynthesis
Absorbed light that is unconverted is dissipated primarily as heat , with a small fraction ( 1 -- 2 % ) re-emitted as chlorophyll fluorescence at longer (
redder ) wavelengths . This fact allows measurement of the light reaction of photosynthesis by using chlorophyll fluorometers . Actual plants ' photosynthetic
efficiency varies with the frequency of the light being converted , light intensity , temperature and proportion of carbon dioxide in the atmosphere , and can
vary from 0.1 % to 8 % . By comparison , solar panels convert light into electric energy at an efficiency of approximately 6 -- 20 % for mass - produced panels
, and above 40 % in laboratory devices . The efficiency of both light and dark reactions can be measured but the relationship between the two can be complex .
For example , the ATP and NADPH energy molecules , created by the light reaction , can be used for carbon fixation or for photorespiration in C plants .
Electrons may also flow to other electron sinks . For this reason , it is not uncommon for authors to differentiate between work done under non-photorespiratory
conditions and under photorespiratory conditions .
</item 1>

<item 2>
Photosynthesis
Z scheme The `` Z scheme '' In plants , light - dependent reactions occur in the thylakoid membranes of the chloroplasts where they drive the synthesis of ATP
and NADPH . The light - dependent reactions are of two forms : cyclic and non-cyclic . In the non-cyclic reaction , the photons are captured in the light -
harvesting antenna complexes of photosystem II by chlorophyll and other accessory pigments ( see diagram at right ) . The absorption of a photon by the antenna
complex frees an electron by a process called photoinduced charge separation . The antenna system is at the core of the chlorophyll molecule of the photosystem
II reaction center . That freed electron is transferred to the primary electron - acceptor molecule , pheophytin . As the electrons are shuttled through an
electron transport chain ( the so - called Z - scheme shown in the diagram ) , it initially functions to generate a chemiosmotic potential by pumping proton
cations ( H ) across the membrane and into the thylakoid space .
</item 2>

<item 3>
Photosynthesis
The overall equation for the light - dependent reactions under the conditions of non-cyclic electron flow in green plants is : 2 H O + 2 NADP + 3 ADP + 3 P +
light → 2 NADPH + 2 H + 3 ATP + O Not all wavelengths of light can support photosynthesis . The photosynthetic action spectrum depends on the type of accessory
pigments present . For example , in green plants , the action spectrum resembles the absorption spectrum for chlorophylls and carotenoids with absorption peaks
in violet - blue and red light . In red algae , the action spectrum is blue - green light , which allows these algae to use the blue end of the spectrum to grow
in the deeper waters that filter out the longer wavelengths ( red light ) used by above ground green plants . The non-absorbed part of the light spectrum is
what gives photosynthetic organisms their color ( e.g. , green plants , red algae , purple bacteria ) and is the least effective for photosynthesis in the
respective organisms .
</item 3>

<item 4>
Photosynthesis
In plants , algae and cyanobacteria , long - term energy storage in the form of sugars is produced by a subsequent sequence of light - independent reactions
called the Calvin cycle ; some bacteria use different mechanisms , such as the reverse Krebs cycle , to achieve the same end . In the Calvin cycle , atmospheric
carbon dioxide is incorporated into already existing organic carbon compounds , such as ribulose bisphosphate ( RuBP ) . Using the ATP and NADPH produced by the
light - dependent reactions , the resulting compounds are then reduced and removed to form further carbohydrates , such as glucose . The first photosynthetic
organisms probably evolved early in the evolutionary history of life and most likely used reducing agents such as hydrogen or hydrogen sulfide , rather than
water , as sources of electrons . Cyanobacteria appeared later ; the excess oxygen they produced contributed directly to the oxygenation of the Earth , which
rendered the evolution of complex life possible . Today , the average rate of energy capture by photosynthesis globally is approximately 130 terawatts , which
is about three times the current power consumption of human civilization . Photosynthetic organisms also convert around 100 -- 115 thousand million metric
tonnes of carbon into biomass per year .
</item 4>

<item 5>
Photosynthesis
Louis N.M. Duysens and Jan Amesz discovered that chlorophyll a will absorb one light , oxidize cytochrome f , chlorophyll a ( and other pigments ) will absorb
another light , but will reduce this same oxidized cytochrome , stating the two light reactions are in series . Development of the concept In 1893 , Charles
Reid Barnes proposed two terms , photosyntax and photosynthesis , for the biological process of synthesis of complex carbon compounds out of carbonic acid , in
the presence of chlorophyll , under the influence of light . Over time , the term photosynthesis came into common usage as the term of choice . Later discovery
of anoxygenic photosynthetic bacteria and photophosphorylation necessitated redefinition of the term . C3 : C4 photosynthesis Research After WWII at late 1940
at the University of California , Berkeley , the details of photosynthetic carbon metabolism were sorted out by the chemists Melvin Calvin , Andrew Benson ,
James Bassham and a score of students and researchers utilizing the carbon - 14 isotope and paper chromatography techniques .
</item 5>

<item 6>
Photosynthesis
In general outline , photosynthesis is the opposite of cellular respiration , in which glucose and other compounds are oxidized to produce carbon dioxide and
water , and to release chemical energy ( an exothermic reaction ) to drive the organism 's metabolism . The two processes , reduction of carbon dioxide to
carbohydrate and then later oxidation of the carbohydrate , are distinct : photosynthesis and cellular respiration take place through a different sequence of
chemical reactions and in different cellular compartments . The general equation for photosynthesis as first proposed by Cornelius van Niel is therefore : CO +
2H A + photons → ( ​ CH O ​ ) + 2A + H O carbon dioxide + electron donor + light energy → carbohydrate + oxidized electron donor + water Since water is used as
the electron donor in oxygenic photosynthesis , the equation for this process is : CO + 2H O + photons → ( CH O ) + O + H O carbon dioxide + water + light
energy → carbohydrate + oxygen + water This equation emphasizes that water is both a reactant in the light - dependent reaction and a product of the light -
independent reaction ,
</item 6>

<item 7>
Photosynthesis
These are , of course , the light - dependent ' photochemical ' temperature - independent stage , and the light - independent , temperature - dependent stage .
Second , Blackman 's experiments illustrate the concept of limiting factors . Another limiting factor is the wavelength of light . Cyanobacteria , which reside
several meters underwater , can not receive the correct wavelengths required to cause photoinduced charge separation in conventional photosynthetic pigments .
To combat this problem , a series of proteins with different pigments surround the reaction center . This unit is called a phycobilisome . Carbon dioxide levels
and photorespiration Photorespiration As carbon dioxide concentrations rise , the rate at which sugars are made by the light - independent reactions increases
until limited by other factors . RuBisCO , the enzyme that captures carbon dioxide in the light - independent reactions , has a binding affinity for both carbon
dioxide and oxygen . When the concentration of carbon dioxide is high , RuBisCO will fix carbon dioxide . However , if the carbon dioxide concentration is low ,
RuBisCO will bind oxygen instead of carbon dioxide . This process , called photorespiration , uses energy , but does not produce sugars .
</item 7>

<item 8>
Photosynthesis
Photosynthesis is largely responsible for producing and maintaining the oxygen content of the Earth 's atmosphere , and supplies all of the organic compounds
and most of the energy necessary for life on Earth . Although photosynthesis is performed differently by different species , the process always begins when
energy from light is absorbed by proteins called reaction centres that contain green chlorophyll pigments . In plants , these proteins are held inside
organelles called chloroplasts , which are most abundant in leaf cells , while in bacteria they are embedded in the plasma membrane . In these light - dependent
reactions , some energy is used to strip electrons from suitable substances , such as water , producing oxygen gas . The hydrogen freed by the splitting of
water is used in the creation of two further compounds that act as an immediate energy storage means : reduced nicotinamide adenine dinucleotide phosphate (
NADPH ) and adenosine triphosphate ( ATP ) , the `` energy currency '' of cells .
</item 8>

<item 9>
Photosynthesis
The process is most productive when the absorption of quanta are equal in both the PSII and PSI , assuring that input energy from the antenna complex is divided
between the PSI and PSII system , which in turn powers the photochemistry . Melvin Calvin works in his photosynthesis laboratory . Robert Hill thought that a
complex of reactions consisting of an intermediate to cytochrome b ( now a plastoquinone ) , another is from cytochrome f to a step in the carbohydrate -
generating mechanisms . These are linked by plastoquinone , which does require energy to reduce cytochrome f for it is a sufficient reductant . Further
experiments to prove that the oxygen developed during the photosynthesis of green plants came from water , were performed by Hill in 1937 and 1939 . He showed
that isolated chloroplasts give off oxygen in the presence of unnatural reducing agents like iron oxalate , ferricyanide or benzoquinone after exposure to light
. The Hill reaction is as follows : 2 H O + 2 A + ( light , chloroplasts ) → 2 AH + O where A is the electron acceptor .
</item 9>

<item 10>
Cellular respiration
lipogenesis ) Fatty acid metabolism Fatty acid degradation ( Beta oxidation ) Fatty acid synthesis Other Steroid metabolism Sphingolipid metabolism Eicosanoid
metabolism Ketosis Reverse cholesterol transport Amino acid Amino acid synthesis Urea cycle Nucleotide metabolism Purine metabolism Nucleotide salvage
Pyrimidine metabolism Other Metal metabolism Iron metabolism Ethanol metabolism Metabolism map Carbon Fixation Photo - respiration Pentose Phosphate Pathway
Citric Acid Cycle Glyoxylate Cycle Urea Cycle Fatty Acid Synthesis Fatty Acid Elongation Beta Oxidation Peroxisomal Beta Oxidation Glyco - genolysis Glyco -
genesis Glyco - lysis Gluconeo - genesis Decarb - oxylation Fermentation Keto - lysis Keto - genesis feeders to Gluconeo - genesis Direct / C4 / CAM Carbon
Intake Light Reaction Oxidative Phosphorylation Amino Acid Deamination Citrate Shuttle Lipogenesis Lipolysis Steroidogenesis MVA Pathway MEP Pathway Shikimate
Pathway Transcription & Replication Translation Proteolysis Glycosy - lation Sugar Acids Double / Multiple Sugars & Glycans Simple Sugars Inositol - P Amino
</item 10>

<item 11>
Photosynthesis
IOSR Journal of Pharmacy and Biological Sciences . 12 ( 6 ) : 65 - 67 . doi : 10.9790 / 3008 - 1206026567 . ISSN 2319 - 7676 . Photosystem II is the only known
biological enzyme that carries out this oxidation of water . The hydrogen ions released contribute to the transmembrane chemiosmotic potential that leads to ATP
synthesis . Oxygen is a waste product of light - dependent reactions , but the majority of organisms on Earth use oxygen for cellular respiration , including
photosynthetic organisms . Light - independent reactions Calvin cycle Main articles : Calvin cycle , Carbon fixation , and Light - independent reactions In the
light - independent ( or `` dark '' ) reactions , the enzyme RuBisCO captures CO from the atmosphere and , in a process called the Calvin - Benson cycle , it
uses the newly formed NADPH and releases three - carbon sugars , which are later combined to form sucrose and starch .
</item 11>

<item 12>
Photosynthesis
An ATP synthase enzyme uses that chemiosmotic potential to make ATP during photophosphorylation , whereas NADPH is a product of the terminal redox reaction in
the Z - scheme . The electron enters a chlorophyll molecule in Photosystem I . There it is further excited by the light absorbed by that photosystem . The
electron is then passed along a chain of electron acceptors to which it transfers some of its energy . The energy delivered to the electron acceptors is used to
move hydrogen ions across the thylakoid membrane into the lumen . The electron is eventually used to reduce the co-enzyme NADP with a H to NADPH ( which has
functions in the light - independent reaction ) ; at that point , the path of that electron ends . The cyclic reaction is similar to that of the non-cyclic ,
but differs in that it generates only ATP , and no reduced NADP ( NADPH ) is created .
</item 12>

<item 13>
Photosynthesis
Light - dependent reactions Light - dependent reactions of photosynthesis at the thylakoid membrane Main article : Light - dependent reactions In the light -
dependent reactions ( mainly three vital reaction steps : ( I ) Hill and Bendall 's Z - scheme of cyclic and non-cyclic reactions , ( II ) Mitchell 's chemi -
osmosis for ATP synthesis and ( III ) Dolai 's S - state diagrams in water - splitting ) , one molecule of the pigment chlorophyll absorbs one photon and loses
one electron . This electron is passed to a modified form of chlorophyll called pheophytin , which passes the electron to a quinone molecule , starting the flow
of electrons down an electron transport chain that leads to the ultimate reduction of NADP to NADPH . In addition , this creates a proton gradient ( energy
gradient ) across the chloroplast membrane , which is used by ATP synthase in the synthesis of ATP . The chlorophyll molecule ultimately regains the electron it
lost when a water molecule is split in a process called photolysis , which releases a dioxygen ( O ) molecule as a waste product .
</item 13>

<item 14>
Photosynthesis
The cyclic reaction takes place only at photosystem I. Once the electron is displaced from the photosystem , the electron is passed down the electron acceptor
molecules and returns to photosystem I , from where it was emitted , hence the name cyclic reaction . Water photolysis Main articles : Photodissociation and
Oxygen evolution The NADPH is the main reducing agent produced by chloroplasts , which then goes on to provide a source of energetic electrons in other cellular
reactions . Its production leaves chlorophyll in photosystem I with a deficit of electrons ( chlorophyll has been oxidized ) , which must be balanced by some
other reducing agent that will supply the missing electron . The excited electrons lost from chlorophyll from photosystem I are supplied from the electron
transport chain by plastocyanin . However , since photosystem II is the first step of the Z - scheme , an external source of electrons is required to reduce its
oxidized chlorophyll a molecules . The source of electrons in green - plant and cyanobacterial photosynthesis is water .
</item 14>

<item 15>
Photosynthesis
but canceling n water molecules from each side gives the net equation : CO + H O + photons → ( CH O ) + O carbon dioxide + water + light energy → carbohydrate +
oxygen Other processes substitute other compounds ( such as arsenite ) for water in the electron - supply role ; for example some microbes use sunlight to
oxidize arsenite to arsenate : The equation for this reaction is : CO + ( AsO 3 − 3 ) + photons → ( AsO 3 − 4 ) + CO carbon dioxide + arsenite + light energy →
arsenate + carbon monoxide ( used to build other compounds in subsequent reactions ) Photosynthesis occurs in two stages . In the first stage , light -
dependent reactions or light reactions capture the energy of light and use it to make the energy - storage molecules ATP and NADPH . During the second stage ,
the light - independent reactions use these products to capture and reduce carbon dioxide . Most organisms that utilize oxygenic photosynthesis use visible
light for the light - dependent reactions , although at least three use shortwave infrared or , more specifically , far - red radiation . Some organisms employ
even more radical variants of photosynthesis .
</item 15>

<item 16>
Photosynthesis
The overall equation for the light - independent reactions in green plants is 3 CO + 9 ATP + 6 NADPH + 6 H → C H O - phosphate + 9 ADP + 8 P + 6 NADP + 3 H O
Overview of the Calvin cycle and carbon fixation Carbon fixation produces the intermediate three - carbon sugar product , which is then converted to the final
carbohydrate products . The simple carbon sugars produced by photosynthesis are then used in the forming of other organic compounds , such as the building
material cellulose , the precursors for lipid and amino acid biosynthesis , or as a fuel in cellular respiration . The latter occurs not only in plants but also
in animals when the energy from plants is passed through a food chain . The fixation or reduction of carbon dioxide is a process in which carbon dioxide
combines with a five - carbon sugar , ribulose 1 , 5 - bisphosphate , to yield two molecules of a three - carbon compound , glycerate 3 - phosphate , also known
as 3 - phosphoglycerate .
</item 16>

<item 17>
Photosynthesis
A highly simplified summary is : 2 glycolate + ATP → 3 - phosphoglycerate + carbon dioxide + ADP + NH The salvaging pathway for the products of RuBisCO
oxygenase activity is more commonly known as photorespiration , since it is characterized by light - dependent oxygen consumption and the release of carbon
dioxide . See also Environment portal Ecology portal Earth sciences portal Metabolism portal Jan Anderson ( scientist ) Artificial photosynthesis Calvin -
Benson cycle Carbon fixation Cellular respiration Chemosynthesis Integrated fluorometer Light - dependent reaction Organic reaction Photobiology Photoinhibition
Photosynthetic reaction center Photosynthetically active radiation Photosystem Photosystem I Photosystem II Quantum biology Radiosynthesis Red edge Vitamin D
Hill reaction References Jump up ^ `` photosynthesis '' . Online Etymology Dictionary . Jump up ^ φῶς . Liddell , Henry George ; Scott , Robert ; A Greek --
English Lexicon at the Perseus Project Jump up ^ σύνθεσις .
</item 17>

<item 18>
Photosynthesis
Cornelis Van Niel made key discoveries explaining the chemistry of photosynthesis . By studying purple sulfur bacteria and green bacteria he was the first to
demonstrate that photosynthesis is a light - dependent redox reaction , in which hydrogen reduces carbon dioxide . Robert Emerson discovered two light reactions
by testing plant productivity using different wavelengths of light . With the red alone , the light reactions were suppressed . When blue and red were combined
, the output was much more substantial . Thus , there were two photosystems , one absorbing up to 600 nm wavelengths , the other up to 700 nm . The former is
known as PSII , the latter is PSI . PSI contains only chlorophyll `` a '' , PSII contains primarily chlorophyll `` a '' with most of the available chlorophyll
`` b '' , among other pigment . These include phycobilins , which are the red and blue pigments of red and blue algae respectively , and fucoxanthol for brown
algae and diatoms .
</item 18>

<item 19>
Photosynthesis
Forestry Horticulture Lists Related topics Botanical terms Botanists by author abbreviation Botanical expedition Portal WikiProject Metabolism map Carbon
Fixation Photo - respiration Pentose Phosphate Pathway Citric Acid Cycle Glyoxylate Cycle Urea Cycle Fatty Acid Synthesis Fatty Acid Elongation Beta Oxidation
Peroxisomal Beta Oxidation Glyco - genolysis Glyco - genesis Glyco - lysis Gluconeo - genesis Decarb - oxylation Fermentation Keto - lysis Keto - genesis
feeders to Gluconeo - genesis Direct / C4 / CAM Carbon Intake Light Reaction Oxidative Phosphorylation Amino Acid Deamination Citrate Shuttle Lipogenesis
Lipolysis Steroidogenesis MVA Pathway MEP Pathway Shikimate Pathway Transcription & Replication Translation Proteolysis Glycosy - lation Sugar Acids Double /
Multiple Sugars & Glycans Simple Sugars Inositol - P Amino Sugars & Sialic Acids Nucleotide Sugars Hexose - P Triose - P Glycerol P - glycerates Pentose - P
Tetrose - P Propionyl - CoA Succinate Acetyl - CoA
</item 19>

<item 20>
Photosynthesis
Contents ( hide ) 1 Overview 2 Photosynthetic membranes and organelles 3 Light - dependent reactions 3.1 Z scheme 3.2 Water photolysis 4 Light - independent
reactions 4.1 Calvin cycle 4.2 Carbon concentrating mechanisms 4.2. 1 On land 4.2. 2 In water 5 Order and kinetics 6 Efficiency 7 Evolution 7.1 Symbiosis and
the origin of chloroplasts 7.2 Cyanobacteria and the evolution of photosynthesis 8 Discovery 8.1 Development of the concept 8.2 C3 : C4 photosynthesis research
9 Factors 9.1 Light intensity ( irradiance ) , wavelength and temperature 9.2 Carbon dioxide levels and photorespiration 10 See also 11 References 12 Further
reading 12.1 Books 12.2 Papers 13 External links Overview Photosynthesis changes sunlight into chemical energy , splits water to liberate O , and fixes CO into
sugar . Photosynthetic organisms are photoautotrophs , which means that they are able to synthesize food directly from carbon dioxide and water using energy
from light .
</item 20>
=== END ITEM id=f0ae60226f079987 ===

=== ITEM id=3f213e4938c93853 ===
Gold sentences and facts:
Sentence 0: Kresy Wschodnie or Kresy (] , Eastern Borderlands, or Borderlands) was a region of the Second Polish Republic during the interwar period constituting nearly half of the territory of the state; where the ethnic Poles, being the largest group, were roughly equal in their number to the size of the national minorities (with notable exceptions).
  Fact 0.0: Kresy Wschodnie, also called Kresy, Eastern Borderlands, or Borderlands, was a region of the Second Polish Republic during the interwar period.
  Fact 0.1: Kresy constituted nearly half of the territory of the Second Polish Republic.
  Fact 0.2: In Kresy, ethnic Poles were the largest group.
  Fact 0.3: In Kresy, ethnic Poles were roughly equal in number to the size of the national minorities.
  Fact 0.4: The rough equality of ethnic Poles with the national minorities in Kresy had notable exceptions.
Sentence 1:  It was drawn for the first time by the Supreme War Council as the demarcation line between the newly emerging states, the Second Polish Republic, and the Soviet Union.
  Fact 1.0: Kresy was drawn for the first time by the Supreme War Council.
  Fact 1.1: Kresy was drawn as the demarcation line between the newly emerging states, the Second Polish Republic and the Soviet Union.

Retrieved items:
<item 1>
The material covers several Indigenous histories and conflicts: the Westervelt massacre killed 17 Dutch settlers, including ten Westervelts, and prompted some
to join George Rogers Clark’s militia; the Pottawatomie killings by John Brown’s abolitionists were part of Bleeding Kansas. Cheyenne topics include governance,
military societies, peace chief Lean Bear, warrior Ehyophsta, Northern Cheyenne Reservation and its Lame Deer headquarters, and Chief Dull Knife College.
Concho’s
</item 1>

<item 2>
Seneca River Crossing Canals Historic District
Seneca River Crossing Canals Historic District is a national historic district located at Montezuma and Tyre in Cayuga and Seneca Counties, New York.

 The district includes more than a mile of the Enlarged Erie Canal prism (built here between 1849 and 1857); towpath and heelpath; a drydock; the remains of the
Richmond (Montezuma) Aqueduct crossing the Seneca River; remnants of the original Erie Canal, built between 1817 and 1825 and including Lock #62 and piers of
the original mule bridge from that era; and a culvert that carries a stream beneath the Enlarged Erie Canal.
</item 2>

<item 3>
Province of New Jersey
The Province of New Jersey was one of the Middle Colonies of Colonial America and became the U.S. state of New Jersey in 1776.

 The province had originally been settled by Europeans as part of New Netherland, but came under English rule after the surrender of Fort Amsterdam in 1664,
becoming a proprietary colony.

 The English then renamed the province after the Isle of Jersey in the English Channel.

 The Dutch Republic reasserted control for a brief period in 1673–1674.

 After that it consisted of two political divisions, East Jersey and West Jersey, until they were united as a royal colony in 1702.

 The original boundaries of the province were slightly larger than the current state, extending into a part of the present state of New York, until the border
was finalized in 1773.
</item 3>

<item 4>
Beaver and Erie Canal
The Beaver and Erie Canal, also known as the Erie Extension Canal, was part of the Pennsylvania Canal system and consisted of three sections: the Beaver
Division, the Shenango Division, and the Conneaut Division.

 The canal ran 136 mi north–south near the western edge of the state from the Ohio River to Lake Erie through Beaver County, Lawrence County, Mercer County,
Crawford County, and Erie County, Pennsylvania.
</item 4>

<item 5>
History of the New Jersey State Constitution
Originally, the state of New Jersey was a single British colony, the Province of New Jersey.

 After the English Civil War, Charles II assigned New Jersey as a proprietary colony to be held jointly by Sir George Carteret and John Berkeley, 1st Baron
Berkeley of Stratton.

 Eventually, the collection of land fees, or quit-rents, from colonists proved inadequate for colonial profitability.

 Sir George Carteret sold his share of the colony to the Quakers in 1673.

 Following the sale, the land was divided into East and West Jersey.

 In 1681, West Jersey adopted a constitution.

 In 1683, East Jersey adopted one as well.

 In 1702, the colonies were united again under Anne, Queen of Great Britain, and adopted a constitution in 1776.
</item 5>

<item 6>
In 1780, Indigenous allies ambushed Jacobus Westervelt’s 41-person Dutch settler caravan in Kentucky; 17 died, including 10 Westervelts. New Jersey evolved from
Dutch and English rule, split into East and West Jersey, reunited in 1702, and adopted a constitution in 1776. Pennsylvania and New York were proprietary
colonies; charter colonies included Rhode Island, Connecticut, and Massachusetts Bay. Other topics include Great Dismal Swamp maroons, Valley Forge
</item 6>

<item 7>
Kresy
In September 1939, after the Soviet Union joined Nazi Germany in their attack on Poland in accordance with the Molotov–Ribbentrop Pact, the territories were
incorporated into Soviet Ukraine, Belarus and Lithuania in the atmosphere of terror.
</item 7>

<item 8>
William Pynchon
Pynchon's stance led to Springfield aligning with the faraway government of the Massachusetts Bay Colony rather than the more geographically and ideologically
compatible Connecticut Colony.
</item 8>

<item 9>
Lac La Belle and Calumet Railroad
The Lac La Belle and Calumet Railroad was an American, narrow gauge railroad that operated in the Keweenaw Peninsula, or the extreme northern Upper Peninsula of
Michigan.

 The line ran between a stamp mill at Lac La Belle and two copper mines, the Mendota and the Delaware, from 1883 to 1888, when poor economic conditions forced
the line's closure.

 The defunct company and its tracks were later purchased by the Copper Range Company, which converted the line to standard gauge and changed the railroad's name
to the Keweenaw Central.

 This company failed in 1917, and the former Lac La Belle and Calumet tracks were removed in 1918.
</item 9>

<item 10>
Whitewater Canal
The Whitewater Canal, which was built between 1836 and 1847, spanned a distance of seventy-six miles and stretched from Lawrenceburg, Indiana on the Ohio River
to Hagerstown, Indiana.
</item 10>

<item 11>
New York – New Jersey Line War
The New York – New Jersey Line War (also known as the N.J. Line War) refers to a series of skirmishes and raids that took place for over half a century between
1701 and 1765 at the disputed border between two American colonies, the Province of New York and the Province of New Jersey.
</item 11>

<item 12>
Register Cliff
Register Cliff is a sandstone cliff and featured key navigational landmark prominently listed in the 19th century guidebooks about the Oregon Trail, and a place
where many emigrants chiseled the names of their families on the soft stones of the cliff it was one of the key checkpoint landmarks for parties heading west
along the Platte River valley west of Fort John, Wyoming which allowed travelers to verify they were on the correct path up to South Pass and not moving into
impassable mountain terrainsgeographically, it is on the eastern ascent of the Continental divide leading upward out of the great plains in the east of the U.S.
state of Wyoming.

 It is notable as a historic landmark for 'registering' hundreds of emigrants on the Oregon Trail (thus also the other northern Emigrant Trails that split off
farther west such as the California Trail and Mormon Trail) who came to follow custom and inscribed their names on its rocks during the western migrations of
the 19th century.

 An estimated 500,000 emigrants used these trails from 1843–1869, with up to one-tenth dying along the way, usually due to disease.
</item 12>

<item 13>
Monochrom’s fictional Soviet Unterzögersdorf, inspired by creator Johannes Grenzfurthner’s family stories, imagines the USSR’s last enclave in Austria. Liberal
arts were skills for civic participation. The Eastern Bloc comprised Soviet-aligned socialist states; the Warsaw Pact was its military alliance. After WWII,
about 31 million people, including Germans, were displaced across Central and Eastern Europe. The Curzon Line informed Poland’s eastern-border debate; Kresy,
incorporated into Soviet republics
</item 13>

<item 14>
Battle of Berestechko
The Battle of Berestechko (Polish: "Bitwa pod Beresteczkiem" ; Ukrainian: Берестецька битва, Битва під Берестечком ) was fought between the Ukrainian Cossacks,
led by Hetman Bohdan Khmelnytsky, aided by their Crimean Tatar allies, and a Polish army under King John II Casimir.

 It was a battle of a Cossack rebellion in Ukraine that took place in the years 1648–1657 after the expiration of a two-year truce.

 Fought from 28 to 30 June 1651, the battle took place in the province of Volhynia, on the hilly plain south of the Styr River.

 The Polish camp was on the river opposite Berestechko and faced south, towards the Cossack army about two kilometers away, whose right flank was against the
River Pliashivka (Pliashova) and the Tatar army on their left flank.

 It was probably the largest European land battle of the 17th century.
</item 14>

<item 15>
Curzon Line
The history of the Curzon Line, with minor variations, goes back to the period following World War I.

 It was drawn for the first time by the Supreme War Council as the demarcation line between the newly emerging states, the Second Polish Republic, and the
Soviet Union.

 The proposal was put forward by British Foreign Secretary George Curzon, to serve as a diplomatic basis for the future border agreement, and in that form, it
never materialized because the war went on.
</item 15>

<item 16>
The entries span Revolutionary War figures, battles, and units; a Scottish clan battle; a 17th-century Ukrainian-Polish battle; and a Civil War regiment.
Benjamin Logan led Kentucky militia and statehood efforts; his brother John served in Virginia politics and became Kentucky’s first treasurer. Frontier
conflicts included the 1780 Westervelt massacre, 1782 Blue Licks defeat, and Clark’s 1780 Piqua campaign. Other topics include Yorktown, Germantown, the
</item 16>

<item 17>
Anti-Nebraska movement
The Anti-Nebraska movement was a political alignment in the United States formed in opposition to the Kansas-Nebraska Act of 1854 and to its repeal of the
Missouri Compromise provision forbidding slavery in U.S. territories north of latitude 36° 30' N.

 (At the time, the name "Nebraska" could loosely refer to areas west of the Missouri River.)
</item 17>

<item 18>
Kresy
Kresy Wschodnie or Kresy (] , Eastern Borderlands, or Borderlands) was a region of the Second Polish Republic during the interwar period constituting nearly
half of the territory of the state; where the ethnic Poles, being the largest group, were roughly equal in their number to the size of the national minorities
(with notable exceptions).

 Administratively, the territory of Kresy was composed of voivodeships of Lwów, Nowogródek, Polesie, Stanisławów, Tarnopol, Wilno, Wołyń, and the Białystok.

 Today, these territories are divided between Western Ukraine, Western Belarus, and south-eastern Lithuania, with such major cities as Lviv, Vilnius, and Grodno
no longer in Poland.

 In the Second Polish Republic the term "Kresy" roughly equated with the lands beyond the so-called Curzon Line, which was suggested after World War I in
December 1919 by the British Foreign Office as the eastern border of the re-emerging sovereign Republic following the century of partitions.
</item 18>

<item 19>
Tripartite Indenture
The Tripartite Indenture was an agreement made in February 1405 between Owain Glyndŵr, Edmund Mortimer, and Henry Percy, 1st Earl of Northumberland, agreeing to
divide England and Wales up between them at the expense of Henry IV.

 Glyndŵr was to be given Wales, and a substantial part of the west of England, including the English portions of the Welsh Marches.

 Northumberland was to have received the north, as well as Northamptonshire, Norfolk, Warwickshire, and Leicestershire.

 The Mortimers were to have received the rest of southern England.
</item 19>

<item 20>
Treaty of Ceprano (1230)
The Treaty of Ceprano was signed in Ceprano on August 1230 between Pope Gregory IX and Holy Roman Emperor Frederick II.

 Based on the terms of the accord, Frederick agreed not to violate any territories held by the Papacy.

 In return for Frederick's concessions in Sicily, the Pope removed his sentence of excommunication.

 Overall, the treaty helped to establish lines of reconciliation between the Holy Roman Empire and the Roman Catholic Church.
</item 20>
=== END ITEM id=3f213e4938c93853 ===

=== ITEM id=7598d690b736ffd0 ===
Gold sentences and facts:
Sentence 0: The poem survives in a single manuscript , the Cotton Nero A.x. , which also includes three religious narrative poems : Pearl , Purity and Patience . All are thought to have been written by the same unknown author , dubbed the `` Pearl Poet '' or `` Gawain Poet '' , since all four are written in a North West Midland dialect of Middle English .
  Fact 0.0: The poem survives in a single manuscript, the Cotton Nero A.x.
  Fact 0.1: The Cotton Nero A.x. manuscript also includes three religious narrative poems: Pearl, Purity and Patience.
  Fact 0.2: Pearl, Purity and Patience are thought to have been written by the same unknown author.
  Fact 0.3: The unknown author is dubbed the 'Pearl Poet' or 'Gawain Poet'.
  Fact 0.4: The 'Pearl Poet' or 'Gawain Poet' name is given because all four poems are written in a North West Midland dialect of Middle English.
  Fact 0.5: All four poems are written in a North West Midland dialect of Middle English.

Retrieved items:
<item 1>
Sir Gawain and the Green Knight
6 Homoerotic interpretations 8 Modern adaptations 8.1 Books 8.2 Film and television 8.3 Theatre 8.4 Opera 9 References 10 External links Synopsis ( edit ) Sir
Gawain and the Green Knight ( from original manuscript , artist unknown ) In Camelot on New Year 's Day , King Arthur 's court is exchanging gifts and waiting
for the feasting to start when the king asks first to see or hear of an exciting adventure . A gigantic figure , entirely green in appearance and riding a green
horse , rides unexpectedly into the hall . He wears no armour but bears an axe in one hand and a holly bough in the other . Refusing to fight anyone there on
the grounds that they are all too weak to take him on , he insists he has come for a friendly `` Christmas game '' : someone is to strike him once with his axe
on condition that the Green Knight may return the blow in a year and a day . The splendid axe will belong to whoever takes him on .
</item 1>

<item 2>
Sir Gawain and the Green Knight
Sir Gawain and the Green Knight - wikipedia Sir Gawain and the Green Knight Jump to : navigation , search For the 1973 film adaptation , see Gawain and the
Green Knight ( film ) . Sir Gawain and the Green Knight First page of survived manuscript , circa 14th century . Author Anonymous Country Kingdom of England
Language Middle English Genre Poem , chivalric romance , Arthurian and alliterative verse . Publication date 14th century Sir Gawain and the Green Knight (
Middle English : Sir Gawayn and þe Grene Knyȝt ) is a late 14th - century Middle English chivalric romance . It is one of the best known Arthurian stories ,
with its plot combining two types of folklore motifs , the beheading game and the exchange of winnings . The Green Knight is interpreted by some as a
representation of the Green Man of folklore and by others as an allusion to Christ . Written in stanzas of alliterative verse , each of which ends in a rhyming
bob and wheel , it draws on Welsh , Irish , and English stories , as well as the French chivalric tradition .
</item 2>

<item 3>
Sir Gawain and the Green Knight
722 . ^ Jump up to : Hulbert , J.R. `` Syr Gawayn and the Grene Knyzt ( Concluded ) '' . Modern Philology. ( April 1916 ) 13.12 pp. 689 -- 730 . Jump up ^
Jackson , I. `` Sir Gawain 's Coat of Arms . '' The Modern Language Review . ( January 1920 ) 15.1 pp. 77 -- 79 . Jump up ^ Arthur , pp. 33 -- 34 . ^ Jump up to
: Arthur , p. 34 . Jump up ^ Arthur , p. 35 . Jump up ^ Cooke , Jessica ( 1998 ) . `` The Lady 's ' Blushing ' Ring in Sir Gawain and the Green Knight '' . The
Review of English Studies . 49 ( 193 ) : 1 -- 8 . doi : 10.1093 / res / 49.193. 1 . Jump up ^ Andrew , Malcolm ; Ronald Waldron ( 1996 ) . The Poems of the
Pearl Manuscript .
</item 3>

<item 4>
Sir Gawain and the Green Knight
`` King Arthur and King Cornwall '' . In Sir Gawain : Eleven Romances and Tales . Western Michigan University Medieval Institute Publications , 2000 . p. 427 .
ISBN 1 - 879288 - 59 - 1 ^ Jump up to : Lasater , Alice E. Spain to England : A Comparative Study of Arabic , European , and English Literature of the Middle
Ages . University Press of Mississippi , 1974 . ISBN 0 - 87805 - 056 - 6 Jump up ^ Rix , Michael M. `` A Re-Examination of the Castleton Garlanding '' .
Folklore . ( June 1953 ) 64.2 pp. 342 -- 344 Jump up ^ Buchanan , Alice ( June 1932 ) . `` The Irish Framework of Sir Gawain and the Green Knight '' . PLMA. 47
( 2 ) : 315 -- 338 . doi : 10.2307 / 457878 . Jump up ^ . Friedman , Albert B. Morgan le Fay in Sir Gawain and the Green Knight . Medieval Academy of America .
</item 4>

<item 5>
Sir Gawain and the Green Knight
Retrieved 2016 - 03 - 01 . External links ( edit ) Find more aboutSir Gawain and the Green Knightat Wikipedia 's sister projects Definitions from Wiktionary
Media from Wikimedia Commons News from Wikinews Quotations from Wikiquote Texts from Wikisource Learning resources from Wikiversity Online texts High -
resolution , full - sized scan of entire manuscript Sir Gawain and the Green Knight at Archive.org JRR Tolkien and EV Gordon 's Edition The poem in Middle
English Sir Gawain and the Green Knight public domain audiobook at LibriVox ( various translations ) Google Books results General information The Gawain / Pearl
Poet from the University of Calgary The Camelot Project Info on Sir Gawain Luminarium SGGK Website Oxford Bibliographies : Bibliography on Sir Gawain and the
Green Knight BBC documentary tour of locations thought to be found in the poem ... Holywell , the River Mersey , the ' Wild Wirral ' , the Peak District , the
Roaches , and Lud Chapel Sir Gawain Introduction - Article introducing various translations and adaptations of Sir Gawain The Pearl Poet Works Sir Gawain and
the Green Knight Pearl Patience Cleanness St.
</item 5>

<item 6>
Sir Gawain and the Green Knight
( 1980 ) . Christopher Tolkien , ed . Sir Gawain and the Green Knight , Pearl , and Sir Orfeo . Random House . ISBN 978 - 0 - 345 - 27760 - 2 . Jump up ^ White
, Michael ( 2003 ) . Tolkien : A Biography . New American Library . ISBN 0 - 451 - 21242 - 8 . Jump up ^ Farley , Frank E. ( 1930 ) . `` Rev. of Banks , Sir
Gawain , and Andrew , Sir Gawain '' ( PDF ) . Speculum. 5 ( 2 ) : 222 -- 24 . doi : 10.2307 / 2847870 . JSTOR 2847870 . Jump up ^ Baragona , Alan ( 2012 ) . ``
Rev. of Howes , Borroff , Sir Gawain and the Green Knight '' . Journal of English and Germanic Philology. 111 ( 4 ) : 535 -- 38 . doi : 10.5406 / jenglgermphil.
</item 6>

<item 7>
Sir Gawain and the Green Knight
JSTOR 462158 . Jump up ^ Arthur , pp. 121 -- 123 . Jump up ^ Frye , Northrop . Anatomy of Criticism , p. 186 . ISBN 0 - 691 - 01298 - 9 ^ Jump up to : Markman ,
Alan M. `` The Meaning of Sir Gawain and the Green Knight '' . PMLA . ( September 1957 ) 72.4 pp. 574 -- 586 Jump up ^ Sir Gawain and the Green Knight , second
edition . Ed . J.R.R. Tolkien and E.V. Gordon , 1925 , note to lines 2514ff . ASIN B000IPU84U Jump up ^ The Norton Anthology of English Literature , eighth
edition , Vol . BEd Stephen Greenblatt . New York , London : W.W. Norton and Co. , 2006 , p. 213 ( footnote ) . ISBN 0 - 393 - 92833 - 0 Jump up ^ Sir Gawain
and the Green Knight , line 2529 .
</item 7>

<item 8>
Sir Gawain and the Green Knight
doi : 10.5406 / jenglgermphil. 111.4. 0535 . Jump up ^ Hirsch , Edward ( 16 December 2007 ) . `` A Stranger in Camelot '' . The New York Times . p. 7.1 .
Retrieved 16 March 2010 . Jump up ^ Armitage , Simon ( 2007 ) . Sir Gawain and the Green Knight : A New Verse Translation . New York : Norton . ISBN 978 - 0 -
393 - 06048 - 5 . Jump up ^ Mills , Maldwyn ( 1991 ) . `` Review '' . The Yearbook of English Studies . 21 : 336 -- 337 . Jump up ^ `` Sir Gawain and the Green
Knight '' . BBC Four . 17 August 2010 . Retrieved 5 August 2012 . Jump up ^ Stone , Brian ( 1974 ) . Sir Gawain and the Green Knight . Penguin . p. 138 .
</item 8>

<item 9>
Sir Gawain and the Green Knight
Online : The Carle of Carlisle . Jump up ^ Kittredge , George Lyman . A Study of Sir Gawain and the Green Knight . Harvard University Press , 1960 . p. 76 .
ASIN B0006AWBXS Jump up ^ Kittredge , p. 83 Jump up ^ `` Sir Gawain and the Green Knight '' . Sir Gawain and the Green Knight , Pearl , Sir Orfeo . Translated
by J.R.R. Tolkien , New York : Ballantine Books , 1975 . 92 . Jump up ^ Burrow , J.A. A Reading of Sir Gawain and the Green Knight . London : Kegan Paul Ltd. ,
1965 . p. 162 . ISBN 0 - 7100 - 8695 - 4 ^ Jump up to : Burnley , J.D. ( 1973 ) . `` The Hunting Scenes in ' Sir Gawain and the Green Knight ' `` '' . The
Yearbook of English Studies . 3 : 1 -- 9 .
</item 9>

<item 10>
Sir Gawain and the Green Knight
Erkenwald Characters Green Knight Lady Bertilak Poetic style Bob and wheel Alliterative verse Wikiquote Wikisource texts ( hide ) Sir Gawain and the Green
Knight by Pearl Poet Characters Green Knight Gawain Lady Bertilak Guinevere Morgan le Fay Caradoc Film Gawain and the Green Knight ( 1973 ) Sword of the Valiant
( 1984 ) Literature The Squire , His Knight , and His Lady The Hollowing Opera Gawain Related The Greene Knight Honi soit qui mal y pense VIAF : 174581151 LCCN
: n79068347 GND : 4125015 - 1 SUDOC : 028245075 BNF : cb12012068r ( data ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 10>
=== END ITEM id=7598d690b736ffd0 ===
