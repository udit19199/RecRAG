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

=== ITEM id=5154f0823be5f64a ===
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
Photorespiration is a light-dependent pathway that recycles products of RuBisCO’s oxygenase activity. In a simplified reaction, two glycolate molecules and ATP
are converted into 3-phosphoglycerate, carbon dioxide, ADP, and ammonia, while oxygen is consumed and carbon dioxide released. Related topics include the
Calvin–Benson cycle, carbon fixation, photosystems, cellular respiration, and artificial photosynthesis.
</item 1>

<item 2>
Photosynthesis
The cyclic reaction takes place only at photosystem I. Once the electron is displaced from the photosystem , the electron is passed down the electron acceptor
molecules and returns to photosystem I , from where it was emitted , hence the name cyclic reaction . Water photolysis Main articles : Photodissociation and
Oxygen evolution The NADPH is the main reducing agent produced by chloroplasts , which then goes on to provide a source of energetic electrons in other cellular
reactions . Its production leaves chlorophyll in photosystem I with a deficit of electrons ( chlorophyll has been oxidized ) , which must be balanced by some
other reducing agent that will supply the missing electron . The excited electrons lost from chlorophyll from photosystem I are supplied from the electron
transport chain by plastocyanin . However , since photosystem II is the first step of the Z - scheme , an external source of electrons is required to reduce its
oxidized chlorophyll a molecules . The source of electrons in green - plant and cyanobacterial photosynthesis is water .
</item 2>

<item 3>
Photosynthesis
Light - dependent reactions Light - dependent reactions of photosynthesis at the thylakoid membrane Main article : Light - dependent reactions In the light -
dependent reactions ( mainly three vital reaction steps : ( I ) Hill and Bendall 's Z - scheme of cyclic and non-cyclic reactions , ( II ) Mitchell 's chemi -
osmosis for ATP synthesis and ( III ) Dolai 's S - state diagrams in water - splitting ) , one molecule of the pigment chlorophyll absorbs one photon and loses
one electron . This electron is passed to a modified form of chlorophyll called pheophytin , which passes the electron to a quinone molecule , starting the flow
of electrons down an electron transport chain that leads to the ultimate reduction of NADP to NADPH . In addition , this creates a proton gradient ( energy
gradient ) across the chloroplast membrane , which is used by ATP synthase in the synthesis of ATP . The chlorophyll molecule ultimately regains the electron it
lost when a water molecule is split in a process called photolysis , which releases a dioxygen ( O ) molecule as a waste product .
</item 3>

<item 4>
Photosystem II uniquely oxidizes water, releasing hydrogen ions that drive ATP synthesis and oxygen used by most organisms in respiration. In the Calvin–Benson
cycle, RuBisCO fixes atmospheric CO₂ using NADPH to produce three-carbon sugars, later assembled into sucrose and starch. Photosynthesis has light-dependent,
temperature-independent and light-independent, temperature-dependent stages, limited by factors including light wavelength. Underwater cyanobacteria use
pigment-rich phycobilisomes to capture suitable light
</item 4>

<item 5>
Photosynthesis
IOSR Journal of Pharmacy and Biological Sciences . 12 ( 6 ) : 65 - 67 . doi : 10.9790 / 3008 - 1206026567 . ISSN 2319 - 7676 . Photosystem II is the only known
biological enzyme that carries out this oxidation of water . The hydrogen ions released contribute to the transmembrane chemiosmotic potential that leads to ATP
synthesis . Oxygen is a waste product of light - dependent reactions , but the majority of organisms on Earth use oxygen for cellular respiration , including
photosynthetic organisms . Light - independent reactions Calvin cycle Main articles : Calvin cycle , Carbon fixation , and Light - independent reactions In the
light - independent ( or `` dark '' ) reactions , the enzyme RuBisCO captures CO from the atmosphere and , in a process called the Calvin - Benson cycle , it
uses the newly formed NADPH and releases three - carbon sugars , which are later combined to form sucrose and starch .
</item 5>

<item 6>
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
</item 6>

<item 7>
Light-dependent photosynthesis occurs in chloroplast thylakoid membranes. Light excites chlorophyll electrons in photosystems II and I; in non-cyclic flow,
electrons pass through an electron transport chain, creating a proton gradient that drives ATP synthesis. Water splitting replaces lost electrons and releases
oxygen. Electrons ultimately reduce NADP⁺ to NADPH. Cyclic flow produces ATP only. Which wavelengths support photosynthesis depends on pigments: green plants
use mainly violet-blue and red light
</item 7>

<item 8>
Photosynthesis
but canceling n water molecules from each side gives the net equation : CO + H O + photons → ( CH O ) + O carbon dioxide + water + light energy → carbohydrate +
oxygen Other processes substitute other compounds ( such as arsenite ) for water in the electron - supply role ; for example some microbes use sunlight to
oxidize arsenite to arsenate : The equation for this reaction is : CO + ( AsO 3 − 3 ) + photons → ( AsO 3 − 4 ) + CO carbon dioxide + arsenite + light energy →
arsenate + carbon monoxide ( used to build other compounds in subsequent reactions ) Photosynthesis occurs in two stages . In the first stage , light -
dependent reactions or light reactions capture the energy of light and use it to make the energy - storage molecules ATP and NADPH . During the second stage ,
the light - independent reactions use these products to capture and reduce carbon dioxide . Most organisms that utilize oxygenic photosynthesis use visible
light for the light - dependent reactions , although at least three use shortwave infrared or , more specifically , far - red radiation . Some organisms employ
even more radical variants of photosynthesis .
</item 8>

<item 9>
In 1893, Charles Reid Barnes proposed “photosyntax” and “photosynthesis” for light-driven, chlorophyll-dependent synthesis of complex carbon compounds;
“photosynthesis” became standard. Later discoveries of anoxygenic photosynthetic bacteria and photophosphorylation broadened the concept. Duysens and Amesz
showed that two light reactions act in series: one oxidizes cytochrome f, while another reduces it. After World War II, Melvin Calvin, Andrew Benson,
</item 9>

<item 10>
Photosynthesis converts light, CO₂ and water into carbohydrates, usually releasing oxygen. It supplies most biospheric energy and nearly all organic matter:
roughly 100–115 billion tonnes of carbon and 130 terawatts globally each year. In chloroplast or bacterial membranes, photosystems drive electron transport,
water splitting, ATP and NADPH production; the Calvin cycle uses these to fix carbon. Pigments capture light; C₄ and CAM pathways reduce photorespiration. Early
photosynthesis was likely
</item 10>

<item 11>
Photosynthesis
The overall equation for the light - independent reactions in green plants is 3 CO + 9 ATP + 6 NADPH + 6 H → C H O - phosphate + 9 ADP + 8 P + 6 NADP + 3 H O
Overview of the Calvin cycle and carbon fixation Carbon fixation produces the intermediate three - carbon sugar product , which is then converted to the final
carbohydrate products . The simple carbon sugars produced by photosynthesis are then used in the forming of other organic compounds , such as the building
material cellulose , the precursors for lipid and amino acid biosynthesis , or as a fuel in cellular respiration . The latter occurs not only in plants but also
in animals when the energy from plants is passed through a food chain . The fixation or reduction of carbon dioxide is a process in which carbon dioxide
combines with a five - carbon sugar , ribulose 1 , 5 - bisphosphate , to yield two molecules of a three - carbon compound , glycerate 3 - phosphate , also known
as 3 - phosphoglycerate .
</item 11>

<item 12>
Photosynthesis uses light to convert carbon dioxide into carbohydrates, unlike cellular respiration, which oxidizes carbohydrates to release energy; the
processes use different reactions and cellular compartments. In oxygenic photosynthesis, water donates electrons and oxygen is released (net: CO₂ + H₂O + light
→ carbohydrate + O₂). Light-dependent reactions produce ATP and NADPH; light-independent reactions use them to capture and reduce CO₂. Some microbes use
alternative electron donors, such as arsenite, and some
</item 12>

<item 13>
Photosynthesis
The process is most productive when the absorption of quanta are equal in both the PSII and PSI , assuring that input energy from the antenna complex is divided
between the PSI and PSII system , which in turn powers the photochemistry . Melvin Calvin works in his photosynthesis laboratory . Robert Hill thought that a
complex of reactions consisting of an intermediate to cytochrome b ( now a plastoquinone ) , another is from cytochrome f to a step in the carbohydrate -
generating mechanisms . These are linked by plastoquinone , which does require energy to reduce cytochrome f for it is a sufficient reductant . Further
experiments to prove that the oxygen developed during the photosynthesis of green plants came from water , were performed by Hill in 1937 and 1939 . He showed
that isolated chloroplasts give off oxygen in the presence of unnatural reducing agents like iron oxalate , ferricyanide or benzoquinone after exposure to light
. The Hill reaction is as follows : 2 H O + 2 A + ( light , chloroplasts ) → 2 AH + O where A is the electron acceptor .
</item 13>

<item 14>
Photosynthesis is the process by which plants, algae, and cyanobacteria use light energy to convert carbon dioxide and water into energy-storing carbohydrates.
It transforms sunlight into chemical energy that organisms can later use. Water is split during the process, usually releasing oxygen as a by-product. These
organisms are called photoautotrophs because they make food from carbon dioxide and water using light.
</item 14>

<item 15>
Photosynthesis
Louis N.M. Duysens and Jan Amesz discovered that chlorophyll a will absorb one light , oxidize cytochrome f , chlorophyll a ( and other pigments ) will absorb
another light , but will reduce this same oxidized cytochrome , stating the two light reactions are in series . Development of the concept In 1893 , Charles
Reid Barnes proposed two terms , photosyntax and photosynthesis , for the biological process of synthesis of complex carbon compounds out of carbonic acid , in
the presence of chlorophyll , under the influence of light . Over time , the term photosynthesis came into common usage as the term of choice . Later discovery
of anoxygenic photosynthetic bacteria and photophosphorylation necessitated redefinition of the term . C3 : C4 photosynthesis Research After WWII at late 1940
at the University of California , Berkeley , the details of photosynthetic carbon metabolism were sorted out by the chemists Melvin Calvin , Andrew Benson ,
James Bassham and a score of students and researchers utilizing the carbon - 14 isotope and paper chromatography techniques .
</item 15>

<item 16>
Photosynthesis sustains atmospheric oxygen and provides nearly all organic compounds and energy for life. Light is absorbed by chlorophyll-containing reaction
centres in plant chloroplasts or bacterial membranes. Light-dependent reactions split water, releasing oxygen, and use the resulting hydrogen and electrons to
produce NADPH and ATP, which store energy for cells.
</item 16>

<item 17>
Photosynthesis
Cornelis Van Niel made key discoveries explaining the chemistry of photosynthesis . By studying purple sulfur bacteria and green bacteria he was the first to
demonstrate that photosynthesis is a light - dependent redox reaction , in which hydrogen reduces carbon dioxide . Robert Emerson discovered two light reactions
by testing plant productivity using different wavelengths of light . With the red alone , the light reactions were suppressed . When blue and red were combined
, the output was much more substantial . Thus , there were two photosystems , one absorbing up to 600 nm wavelengths , the other up to 700 nm . The former is
known as PSII , the latter is PSI . PSI contains only chlorophyll `` a '' , PSII contains primarily chlorophyll `` a '' with most of the available chlorophyll
`` b '' , among other pigment . These include phycobilins , which are the red and blue pigments of red and blue algae respectively , and fucoxanthol for brown
algae and diatoms .
</item 17>

<item 18>
Photosynthesis
Photosynthesis is largely responsible for producing and maintaining the oxygen content of the Earth 's atmosphere , and supplies all of the organic compounds
and most of the energy necessary for life on Earth . Although photosynthesis is performed differently by different species , the process always begins when
energy from light is absorbed by proteins called reaction centres that contain green chlorophyll pigments . In plants , these proteins are held inside
organelles called chloroplasts , which are most abundant in leaf cells , while in bacteria they are embedded in the plasma membrane . In these light - dependent
reactions , some energy is used to strip electrons from suitable substances , such as water , producing oxygen gas . The hydrogen freed by the splitting of
water is used in the creation of two further compounds that act as an immediate energy storage means : reduced nicotinamide adenine dinucleotide phosphate (
NADPH ) and adenosine triphosphate ( ATP ) , the `` energy currency '' of cells .
</item 18>

<item 19>
Photosynthesis
Z scheme The `` Z scheme '' In plants , light - dependent reactions occur in the thylakoid membranes of the chloroplasts where they drive the synthesis of ATP
and NADPH . The light - dependent reactions are of two forms : cyclic and non-cyclic . In the non-cyclic reaction , the photons are captured in the light -
harvesting antenna complexes of photosystem II by chlorophyll and other accessory pigments ( see diagram at right ) . The absorption of a photon by the antenna
complex frees an electron by a process called photoinduced charge separation . The antenna system is at the core of the chlorophyll molecule of the photosystem
II reaction center . That freed electron is transferred to the primary electron - acceptor molecule , pheophytin . As the electrons are shuttled through an
electron transport chain ( the so - called Z - scheme shown in the diagram ) , it initially functions to generate a chemiosmotic potential by pumping proton
cations ( H ) across the membrane and into the thylakoid space .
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
=== END ITEM id=5154f0823be5f64a ===

=== ITEM id=814a5a31753676bb ===
Gold sentences and facts:
Sentence 0: Spettekaka or spettkaka ("spiddekaga" in native Scanian) is a local dessert of the southern parts of Sweden, chiefly in the province of Scania (Skåne) but also in Halland.
  Fact 0.0: Spettekaka is also called spettkaka.
  Fact 0.1: In native Scanian, spettekaka is called "spiddekaga".
  Fact 0.2: Spettekaka is a local dessert.
  Fact 0.3: Spettekaka is a local dessert of the southern parts of Sweden.
  Fact 0.4: Spettekaka is chiefly found in the province of Scania (Skåne).
  Fact 0.5: Spettekaka is also found in Halland.
Sentence 1: Scanian (   ) is a closely related group of South Swedish dialects spoken in the province of Scania in southern Sweden.
  Fact 1.0: Scanian is a closely related group of South Swedish dialects.
  Fact 1.1: Scanian dialects are spoken in the province of Scania.
  Fact 1.2: Scanian dialects are spoken in southern Sweden.
Sentence 2:  Scanian formed part of the old Scandinavian dialect continuum and are by most historical linguists considered to be an East Danish dialect group, but due to the modern-era influence from Standard Swedish in the region and because traditional dialectology in the Scandinavian countries normally has not considered isoglosses that cut across state borders, the Scanian dialects have normally been treated as a South Swedish dialect group in Swedish dialect research.
  Fact 2.0: Scanian formed part of the old Scandinavian dialect continuum.
  Fact 2.1: Most historical linguists consider Scanian to be an East Danish dialect group.
  Fact 2.2: Standard Swedish has influenced the Scanian dialects in the region in the modern era.
  Fact 2.3: The Scanian dialects have normally been treated as a South Swedish dialect group in Swedish dialect research.
  Fact 2.4: The Scanian dialects have been treated as South Swedish due to the modern-era influence from Standard Swedish in the region.
  Fact 2.5: The Scanian dialects have been treated as South Swedish because traditional dialectology in the Scandinavian countries normally has not considered isoglosses that cut across state borders.

Retrieved items:
<item 1>
German Spitz (Klein)
The German Spitz Klein is a breed of dog of the German Spitz type.

 They are usually classed as a toy or utility breed.
</item 1>

<item 2>
Spengler Cup
The Spengler Cup is an annual invitational ice hockey tournament held in Davos, Switzerland.

 First held in 1923, the Spengler Cup is often cited as the oldest invitational ice hockey tournament in the world.

 The event is hosted by the Swiss team HC Davos and played each year in Davos, Switzerland, between Christmas (December 25) and New Year's Day.

 Currently, all games are held at Vaillant Arena.
</item 2>

<item 3>
Scanian dialect
Scanian (   ) is a closely related group of South Swedish dialects spoken in the province of Scania in southern Sweden.

 Scanian formed part of the old Scandinavian dialect continuum and are by most historical linguists considered to be an East Danish dialect group, but due to
the modern-era influence from Standard Swedish in the region and because traditional dialectology in the Scandinavian countries normally has not considered
isoglosses that cut across state borders, the Scanian dialects have normally been treated as a South Swedish dialect group in Swedish dialect research.

 However, many of the early Scandinavian linguists, including Adolf Noreen and G. Sjöstedt, classified it as "South Scandinavian", and some linguists, such as
Elias Wessén, also considered Old Scanian a separate language, classified apart from both Old Danish and Old Swedish.
</item 3>

<item 4>
Mikawa dialect
The Mikawa dialect (三河弁 , Mikawa-ben ) is a Japanese dialect spoken in eastern half of Aichi Prefecture, former Mikawa Province.

 It is subdivided into western variety centered Okazaki and eastern variety centered Toyohashi.

 The Mikawa dialect is classified into the Gifu-Aichi group of the Tokai-Tosan dialect with the Nagoya dialect spoken in western half of Aichi Prefecture,
however the Mikawa dialect also closes to dialects spoken in western Shizuoka Prefecture and southern Nagano Prefecture.
</item 4>

<item 5>
Upper Saxon German
Upper Saxon (German: "Obersächsisch" ) is an East Central German dialect spoken in much of the modern German State of Saxony and in the adjacent parts of
Saxony-Anhalt and Thuringia.

 Though colloquially called "Saxon" ("Sächsisch" ), it is not to be confused with the Low Saxon dialect group in Northern Germany.

 Upper Saxon is closely linked to the Thuringian dialect spoken in the adjacent areas to the west.
</item 5>

<item 6>
Degagna
A Degagna is a public statutory corporation of territorial division in Switzerland.

 It is characteristic of the Leventina valley in the Canton of Ticino.

 It is a smaller division of a "Vicinanza" and is currently treated as the same as a "patriziato" under Swiss law.

 It began as church-territorial unit, was transformed over time due to economic changes.

 The "Degagna" owns common property, such as pastures, meadows and woods.

 Its members have in common certain rights in the territory owned.

 In the past, the "Degagna" was also in charge of maintenance of roads touching the area of common property.

 It was ruled by a consul, who was elected by a meeting of "degagnesi".

 Under the direction of the consul, the representatives of the "Degagna" are sent to the executive group over the "Vicinanza".
</item 6>

<item 7>
Ghegs
The Ghegs or Gegs (Albanian: "Gegët" ) are one of two major ethnic subgroups of Albanians (the other being the Tosks) differentiated by their cultural,
linguistic, social and religious characteristics.

 The Ghegs live in Albania (north of the Shkumbin river), Kosovo, Macedonia and Montenegro.

 The name Gheg is derived from the term initially used by Orthodox population of pre-Ottoman Albania for confessional denotation when referring to their
Catholic neighbors who converted to Catholicism to better resist the Orthodox Serbs.

 The Ghegs speak Gheg Albanian, one of the two main dialects of Albanian language.

 The social organization of the Ghegs was traditionally tribal, with several distinct tribal groups of Ghegs.
</item 7>

<item 8>
Hänt Extra
Hänt Extra is a Swedish language weekly celebrity and youth magazine published by Aller Media in Stockholm, Sweden.
</item 8>

<item 9>
Appenzell Wars (1401–29): farmers and St. Gallen craftspeople challenged Habsburg and abbey rule. Appenzell Alps span three Swiss cantons. Landes de Gascogne
protects French pine forests, wetlands, and coast. Hungary’s 14-km² Lake Fehér, a protected national-park salt lake, shelters 280 bird species and migrants.
Upper Saxon and South Bergish are distinct German dialect groups. Austria’s UNESCO-listed
</item 9>

<item 10>
Irpinian dialect
The Irpinian dialect, or Irpino, is the dialect spoken in almost all of the comuni in the Province of Avellino in the Italian region of Campania.

 It is a variant of the Neapolitan language but does however differ from pure neapolitan in certain phrases, pronunciation and the use of definite articles.

 The dialect however is heavily influenced by its geographical neighbours.

 For example in the northern area of Avellino, there are some undertones of the accent from Benevento.

 The dialect spoken in Ariano Irpino or the other towns close to the border with Apulia also has a distinct pugliese tone.
</item 10>

<item 11>
Spettekaka
Spettekaka or spettkaka ("spiddekaga" in native Scanian) is a local dessert of the southern parts of Sweden, chiefly in the province of Scania (Skåne) but also
in Halland.

 It is an important part of the Scanian culinary heritage.

 The name means "cake on a spit", and this describes the method of preparation: it is the Swedish variation on the spit cake.
</item 11>

<item 12>
The Saga of Gosta Berling
The Saga of Gosta Berling (Swedish: Gösta Berlings saga ) is a 1924 Swedish romantic drama film directed by Mauritz Stiller and released by AB Svensk
Filmindustri, starring Lars Hanson, Gerda Lundequist and Greta Garbo in her native break-out role on film.

 The film is based on the 1891 debut novel of the same name by the Swedish author and Nobel Prize winner Selma Lagerlöf.

 It is also known as Gosta Berling's Saga, The Story of Gosta Berling and The Atonement of Gosta Berling.
</item 12>

<item 13>
South Bergish
South Bergish (German: "Südbergische Dialekte ") or Upper Bergish (German: "Oberbergische Dialekte ") is a group of German dialects of the Bergisches Land
Region East of the Rhine and approximately south of the Wupper and north of the Sieg.

 These dialects are part of the Ripuarian group and thus are also called East Ripuarian.

 Ripuarian dialects are also spoken west of the Rhine up to the German border, and in some small areas next to the respective borders in Belgium and in the
Netherlands.

 Ripuarian Bergish dialects belong to the Middle German group, and thus are varieties of High German, where they belong to the northmost ones.

 In the North, they border to the East Bergish and the West Bergish aka Low Bergish language groups, which are part of the Low Franconian group like Dutch.
</item 13>

<item 14>
German Spitz
German Spitz is used to refer to both a breed of dog and category or type of dog.

 Several modern breeds have been developed from the German Spitz, and are either registered as separate breeds or as varieties of German Spitz.

 All the "German Spitz type" dogs are dogs of the Spitz type of German origin.

 The Großspitz, Mittelspitz, and Kleinspitz breeds of "German Spitz type" are also called the German Spitz in English.
</item 14>

<item 15>
Scandinavian folklore
Scandinavian folklore or Nordic folklore is the folklore of Norway, Sweden, Finland, Denmark, Iceland and the Faroe Islands.
</item 15>

<item 16>
Scoliopus
Scoliopus, or fetid adderstongue, is a genus of plant within the Liliaceae family consisting of two species, "Scoliopus bigelovii" and "S. hallii."

 Both are found in deep shaded forests, primarily in the coastal counties of the western United States from central California to northern Oregon.

 The name ""Scoliopus"" derives from the Greek words "skolios" and "pous", meaning curved foot, a reference to the shape of the pedicel.

 Taxonomists believe that "Scoliopus" is closely related to "Calochortus", "Prosartes", "Streptopus" and "Tricyrtis", which all have creeping rhizomes as well
as styles that divide at the tip.
</item 16>

<item 17>
Hakata dialect
Hakata dialect (博多弁 , Hakata-ben ) is a Japanese dialect spoken in Fukuoka city.

 Hakata dialect originated in Hakata commercial district, while a related Fukuoka dialect (福岡弁 , Fukuoka-ben ) was spoken in the central district.

 Hakata dialect has spread throughout the city and its suburbs.

 Most of Japanese regard Hakata dialect as the dialect typical of Fukuoka, so it is sometimes called "Fukuoka-ben".
</item 17>

<item 18>
Erotikon (1920 film)
Erotikon is a 1920 Swedish romantic comedy film directed by Mauritz Stiller, starring Tora Teje, Karin Molander, Anders de Wahl and Lars Hanson.

 It is based on the 1917 play "A kék róka" by Ferenc Herczeg.

 The story revolves around an entomology professor obsessed with the sexual life of bugs, and his easygoing wife who is courted by two suitors.
</item 18>

<item 19>
Nagoya dialect
The Nagoya dialect (名古屋弁 , Nagoya-ben ) is a Japanese dialect spoken in Nagoya, Aichi Prefecture.

 In a wide sense, Nagoya dialect means the dialect in the western half of the prefecture (formerly part of Owari Province), and in that case, it is also called
Owari dialect (尾張弁 "Owari-ben").

 The dialect spoken in the eastern half of the prefecture (formerly part of Mikawa Province) is different from Nagoya dialect and called Mikawa dialect (三河弁
"Mikawa-ben").
</item 19>

<item 20>
Skogsrå
The skogsrå , (Forest Rå), "Skogsfrun" (The Mistress of the Forest), "Skogssnuvan", "Skogsnymfen" (Forest Nymph), "Råndan" (the Rå) or "huldra", was a mythical
creature of the forest, or Rå, in Swedish folklore.
</item 20>
=== END ITEM id=814a5a31753676bb ===

=== ITEM id=b476a4cf67ae02ab ===
Gold sentences and facts:
Sentence 0: Spike , occasionally referred to as Butch or Killer , is a stern but occasionally dumb American bulldog who is particularly disapproving of cats , but a softie when it comes to mice ( though in his debut appearance , Dog Trouble , Spike goes after both Tom and Jerry ) , and later , his son Tyke . In the shorts Jerry would often try to get Tom in trouble with Spike making him a shoo - in for a beating from the bulldog . Spike has a few weaknesses that Tom tries to capitalize upon : his possessiveness about his bone and his ticklishness . He made his first appearance in the 1942 Tom and Jerry cartoon Dog Trouble , and his first speaking role was in 1944 's The Bodyguard , where he was voiced by Billy Bletcher up until 1949 , from which point he was voiced by Daws Butler . Unlike his father Spike , Tyke does not speak . He only communicates by yapping , whimpering , growling , facial expressions and wagging his tail . In Tom and Jerry Kids , Tyke does have a speaking role in the program and is the first time that viewers were able to hear Tyke speak . Spike is very protective towards his son and gets very angry at Tom if Tyke is bothered or harmed . Although Tyke has spoken in Tom and Jerry Kids , he has laughed in one Tom and Jerry short . After Daws Butler , Maurice LaMarche , Frank Welker , John DiMaggio , Michael Donovan , Phil LaMarr and currently Rick Zieff would all perform Spike 's voice . Tyke 's vocal effects are provided by Frank Welker and speaking roles by Patric Zimmerman .
  Fact 0.0: Spike is occasionally referred to as Butch or Killer.
  Fact 0.1: Spike is a stern but occasionally dumb American bulldog.
  Fact 0.2: Spike is particularly disapproving of cats.
  Fact 0.3: Spike is a softie when it comes to mice.
  Fact 0.4: In his debut appearance, Dog Trouble, Spike goes after both Tom and Jerry.
  Fact 0.5: Spike later appears with his son, Tyke.
  Fact 0.6: In the shorts, Jerry would often try to get Tom in trouble with Spike.
  Fact 0.7: Jerry's trouble-making makes Tom a shoo-in for a beating from the bulldog Spike.
  Fact 0.8: Spike has a few weaknesses.
  Fact 0.9: Tom tries to capitalize on Spike's weaknesses.
  Fact 0.10: Spike's weaknesses include his possessiveness about his bone.
  Fact 0.11: Spike's weaknesses include his ticklishness.
  Fact 0.12: Spike made his first appearance in the 1942 Tom and Jerry cartoon Dog Trouble.
  Fact 0.13: Spike's first speaking role was in 1944's The Bodyguard.
  Fact 0.14: Billy Bletcher voiced Spike up until 1949.
  Fact 0.15: From 1949 onward, Spike was voiced by Daws Butler.
  Fact 0.16: Tyke does not speak, unlike his father Spike.
  Fact 0.17: Tyke only communicates by yapping.
  Fact 0.18: Tyke communicates by whimpering.
  Fact 0.19: Tyke communicates by growling.
  Fact 0.20: Tyke communicates by facial expressions.
  Fact 0.21: Tyke communicates by wagging his tail.
  Fact 0.22: Tyke has a speaking role in Tom and Jerry Kids.
  Fact 0.23: Tom and Jerry Kids was the first time viewers were able to hear Tyke speak.
  Fact 0.24: Spike is very protective towards his son Tyke.
  Fact 0.25: Spike gets very angry at Tom if Tyke is bothered or harmed.
  Fact 0.26: Tyke has spoken in Tom and Jerry Kids.
  Fact 0.27: Tyke has laughed in one Tom and Jerry short.
  Fact 0.28: After Daws Butler, Maurice LaMarche performed Spike's voice.
  Fact 0.29: After Daws Butler, Frank Welker performed Spike's voice.
  Fact 0.30: After Daws Butler, John DiMaggio performed Spike's voice.
  Fact 0.31: After Daws Butler, Michael Donovan performed Spike's voice.
  Fact 0.32: After Daws Butler, Phil LaMarr performed Spike's voice.
  Fact 0.33: Rick Zieff currently performs Spike's voice.
  Fact 0.34: Frank Welker provides Tyke's vocal effects.
  Fact 0.35: Patric Zimmerman provides Tyke's speaking roles.

Retrieved items:
<item 1>
List of Tom and Jerry characters
Lightning is named as such because in his first short , he practically moved at the speed of lightning . In later cartoons , Lightning often appeared as one of
Tom 's alley cat buddies / rivals . Lightning has the same character design as Butch Cat , but with an orange color ( although his coloring occasionally varies
from film - to - film ) . In Mucho Mouse , he speaks Spanish and is a house cat . He also appears in the Gene Deitch short Switchin ' Kitten . In the Chuck
Jones short Catty - Cornered ( his final appearance ) , Lightning is portrayed with more of an orange - yellow color than before , with the additional changes
of a black tail and ears . Lightning also makes several appearances in Tom and Jerry Tales , often with a red nose and , in two episodes , a bushy tail . Fans
have occasionally confused Lightning with Meathead , though the two are not the same and have appeared side - by - side in two cartoons . Topsy ( edit ) Topsy
is a grey / brown kitten . He is one of Tom 's alley cat friends / foes , although in Professor Tom he befriends Jerry .
</item 1>

<item 2>
List of Tom and Jerry characters
( as a ticking time bomb set by Tom ) . Toots ( edit ) Toots is the name given to three different characters that have appeared infrequently . The first of
these is a fluffy beige cat who appears in Puss n ' Toots and The Mouse Comes to Dinner , the latter being her only speaking role . She also has a cameo in
Smitten Kitten . This version of Toots also appeared in some 1940s Tom and Jerry comics . Toots is also a different cat by the same name who appears in The Zoot
Cat and in the Tom and Jerry Tales episode `` Kitty Cat Blues . '' She has occasionally and erroneously been referred to as `` Sheikie , '' but this is actually
Tom 's nickname , as seen on a gift card in the cartoon . Finally Toots is the name of a mouse who serves as Jerry 's love interest in Blue Cat Blues . King of
France ( edit ) In some of the mouseketeer series of cartoons , Tom serves the king of France . This is an obvious reference to Louis XVI of France , who is
shown as an extremely short - tempered and cruel monarch .
</item 2>

<item 3>
List of Tom and Jerry characters
This backfired and left Mechano with a black face , while crying in frustration . He sneaks back and promptly shoots Tom , who attempts to shoot Mechano back
for his insubordination . However , the shot came out on the wrong end and Tom faints leaving Mechano laughing himself silly . He also appeared in the Tom and
Jerry Tales episode `` Tin Cat of Tomorrow '' where he is named Verminator 7000 . Mechano ( called `` Robot Cat '' ) also appeared as a fighter in the video
game , War of the Whiskers , and was voiced by Dee Bradley Baker . The St. Bernard ( edit ) The St. Bernard is a dog who first appeared in Puttin ' on the Dog
and then again in The A-Tom - Inable Snowman . Unlike other dogs in the series , he is not hostile to cats and even attends Tom medically . Eagle ( edit ) Eagle
is an Eagle that tries to steal Jerry for food from Tom .
</item 3>

<item 4>
List of Tom and Jerry characters
Video games Soundtrack Related William Hanna Joseph Barbera Scott Bradley Hanna - Barbera Founders William Hanna Joseph Barbera Original productions The Atom
Ant / Secret Squirrel Show Birdman Captain Caveman and the Teen Angels CB Bears The Flintstones The Funky Phantom Grape Ape Hong Kong Phooey Huckleberry Hound
Jabberjaw The Jetsons Jonny Quest Loopy De Loop Magilla Gorilla The Hanna - Barbera New Cartoon Series Peter Potamus Quick Draw McGraw The Ruff and Reddy Show
Scooby - Doo Smurfs Snorks Space Ghost Tom and Jerry Top Cat Yogi Bear Wacky Races Amusement attractions Hanna -- Barbera Land The Funtastic World of Hanna -
Barbera Comics Hanna - Barbera Beyond Other media Films Video games See also Characters Retrieved from `` https://en.wikipedia.org/w/index.
</item 4>

<item 5>
List of Tom and Jerry characters
27 Uncle Pecos 2.28 Radio 2.29 Jackass 3 Gene Deitch era 3.1 Clint Clobber 3.2 Mad Scientist 3.3 Thin Lady 4 Chuck Jones era 4.1 Tiny Bulldog 4.2 Porpoise 5 The
Tom and Jerry Show 5.1 Broke 5.2 Robin Ho Ho and his merry men 5.3 Sheriff of Nottingham 5.4 Yvonne Jockalong 5.5 Sergeant Farce 5.6 Alley Cat Gang 6 The Tom
and Jerry Comedy Show 6.1 Droopy 6.2 Barney Bear 6.3 McWolf 7 Tom & Jerry Kids 7.1 Dripple 7.2 Miss Vavoom 7.3 Calaboose Cal 7.4 Urfo 7.5 Clyde 7.6 Kyle the Cat
7.7 Bernie the Swallow 7.8 Wild Mouse 7.9 Moncy 7.10 Sheriff Potgut 7.11 Gator Brothers 7.12 Stinky Jr .
</item 5>

<item 6>
List of Tom and Jerry characters
Trojan Dog ' in Tom and Jerry Comedy Show ) and movies thereafter . In his first appearance , the mad scientist is the owner of Jerry ( who is also his
assistant ) and has numerous cats trapped in a prison . When Jerry picks an orange cat named Lightning , the other cats flee in terror as the scientist pulls
him out for his latest experiment . He switches the mind of the orange cat with that of a bulldog and presents him as his present to Jerry . Thin lady ( edit )
An unnamed thin white lady became Tom 's owner in Buddies Thicker Than Water . Gene Deitch opted not to use Mammy 's character in his shorts , as he felt a ``
stereotypical black housekeep '' character `` did n't work in a modern context . '' Chuck Jones would also use her in The Unshrinkable Jerry Mouse and in the
re-animated version of Saturday Evening Puss . She also appeared in the movie Tom and Jerry : The Fast and the Furry . Like many other early human characters ,
her face was never shown .
</item 6>

<item 7>
List of Tom and Jerry characters
The detective ( edit ) The detective is a detective who is the owner of Tom ( and presumably Jerry too ) . In his absence , Tom and Jerry work as sleuths
themselves , in the process using his name and fame . He appeared in `` Feline Fatale '' , `` One of a Kind '' , `` Haunted Mouse '' , `` Sleuth or Consequences
'' , `` Poof ! '' , `` Bone Dry '' , `` Cat Napped '' , and `` Curse Case Scenario '' . Dr. Bigby ( edit ) Dr. Bigby is an eccentric scientist whose experiments
do n't always often go according to plan ( with Jerry and Napoleon usually being the only ones to see the results ) . Skid ( edit ) Skid is an orange cat that
was always the great leader and also always makes the election of the Top cat . Both Tom and Butch compete for the Golden Fez in the United Mouse Catchers when
they both attempt to capture Jerry . Tom and Jerry movies ( edit ) The following recurring characters were introduced in the various Tom and Jerry movies .
</item 7>

<item 8>
List of Tom and Jerry characters
The most frequent love interest of Tom 's is Toodles Galore , who never has any dialogue in the cartoons . Despite five shorts ending with a depiction of Tom 's
apparent death , his demise is never permanent ; he even reads about his own death in a flashback in Jerry 's Diary . He appears to die in explosions in Mouse
Trouble ( after which he is seen in heaven ) , Yankee Doodle Mouse and in Safety Second , while in The Two Mouseketeers he is guillotined offscreen . Hanna -
Barbera era ( edit ) The following characters were introduced in the theatrical shorts that were directed by William Hanna and Joseph Barbera . Spike and Tyke (
edit ) Main article : Spike and Tyke ( characters ) Spike , occasionally referred to as Butch or Killer , is a stern but occasionally dumb American bulldog who
is particularly disapproving of cats , but a softie when it comes to mice ( though in his debut appearance , Dog Trouble , Spike goes after both Tom and Jerry )
, and later , his son Tyke .
</item 8>

<item 9>
List of Tom and Jerry characters
References ( edit ) Jump up ^ Deitch , Gene ( 2015 ) . Tom and Jerry ... and Gene in Tom and Jerry : The Gene Deitch Collection ( DVD ) . 20th Century Fox . Tom
and Jerry Characters Tom Cat Jerry Mouse Butch Nibbles Spike and Tyke Mammy Two Shoes Theatrical releases Tom and Jerry ( shorts ) Spike and Tyke ( shorts ) The
Movie Cameos Anchors Aweigh Dangerous When Wet DVD releases of shorts Spotlight Collection Golden Collection Chuck Jones Collection Classic Collection Deluxe
Anniversary Collection Gene Deitch Collection Television series Show ( 1975 ) Comedy Show Kids Show episodes Tales Show ( 2014 ) episodes Television specials
Hanna - Barbera 's 50th : A Yabba Dabba Doo Celebration The Mansion Cat Santa 's Little Helpers Direct - to - video films The Magic Ring Blast Off to Mars The
Fast and the Furry Shiver Me Whiskers A Nutcracker Tale Meet Sherlock Holmes The Wizard of Oz Robin Hood and His Merry Mouse Giant Adventure The Lost Dragon Spy
Quest Back to Oz Willy Wonka and the Chocolate Factory Other formats Video games Soundtrack Related William Hanna Joseph Barbera Scott Bradley Hanna - Barbera
Founders William Hanna
</item 9>

<item 10>
List of Tom and Jerry characters
In the Mouseketeer shorts , Nibbles speaks in French and English . He also is not Jerry 's nephew ; rather , he is the son of François Mouse -- who does not
make an appearance , but his name was given in two letters in the short Touché , Pussy Cat ! Nibbles is often mistaken for a girl due to the extaordinarily high
pitched voice . He was voiced by Tara Strong in Tom and Jerry : The Magic Ring , Kath Soucie from 2010 , onwards , and Nancy Cartwright in War of the Whiskers .
Quacker ( edit ) Quacker at the end of That 's My Mommy Another recurring character in the series was Little Quacker the duckling , who was later adapted into
the Hanna - Barbera character Yakky Doodle . He appears in Little Quacker , The Duck Doctor , Just Ducky , Downhearted Duckling , Southbound Duckling , That 's
My Mommy , Happy Go Ducky , and The Vanishing Duck . Quacker talks a lot compared to Tom and Jerry . His voice is a ' duck voice ' similar to Disney 's Donald
Duck .
</item 10>

<item 11>
List of Tom and Jerry characters
In his first appearance , however , Butch was an antagonist , tormenting Tom after Tom 's young girl owner treated him like a baby -- to the point of dressing
Tom up in a diaper , a bonnet , and pink paw mittens . Thus costumed , Tom could n't help but be a figure of fun -- both for Butch and his gang , and for Jerry
. Butch also battles with Tom over Toodles Galore and her affections in a couple of shorts including the 1946 short , Springtime for Thomas and the 1951 short
Casanova Cat . In some cartoons , such as A Mouse in the House , Butch battles with Tom to catch Jerry . He is voiced by Maurice LaMarche in Tom and Jerry : The
Magic Ring , Tony Cervone in The Karate Guard , Colin Murdock in Tom and Jerry Tales , Billy West in Tom and Jerry in War of the Whiskers , and Joey D'Auria in
The Tom and Jerry Show .
</item 11>

<item 12>
List of Tom and Jerry characters
Occasionally , they bond over a mutual sentiment towards an unpleasant experience and their attacking each other is more play than serious attacks . Multiple
shorts show the two getting along with minimal difficulty , and they are more than capable of working together when the situation calls for it , usually against
a third party who manages to torture and humiliate them both . Sometimes this partnership is forgotten quickly when an unexpected event happens , or when one
character feels that the other is no longer necessary . This is the case in Posse Cat , when they agree that Jerry will allow himself to be caught if Tom agrees
to share his reward dinner , but Tom then reneges . Other times however , Tom does keep his promise to Jerry and the partnerships are not quickly dissolved
after the problem is solved . Tom changes his love interest many times . The first love interest is Toots who appears in Puss n ' Toots , and calls him `` Tommy
'' in The Mouse Comes to Dinner . He is also interested in a cat called Toots in The Zoot Cat although she has a different appearance to the original Toots .
</item 12>

<item 13>
List of Tom and Jerry characters
He is based on the character from Robin Hood tales . Yvonne jockalong ( edit ) Love interest to both Tom and Jerry , she appears in Sky Bunny and The Tennis
Menace . Sergeant farce ( edit ) A police officer who appears in See Dr. Jackal and Hide and in The Police Kitten where he is the superior officer to both Tom
and Jerry . Alley Cat Gang ( edit ) The Tom and Jerry Comedy Show ( edit ) The following characters were introduced in the television series The Tom and Jerry
Comedy Show . Droopy ( edit ) Main article : Droopy Dog A Basset Hound often with a miserable look on his face , originally introduced in the Tex Avery shorts
of the 1940s . He first made a poster cameo in Matinee Mouse . He also appeared in the Droopy and Dripple segments of Tom and Jerry Kids . He is sometimes an
adversary of Spike . He would also appear in Tom and Jerry Tales and would appear in the direct - to - video films .
</item 13>

<item 14>
List of Tom and Jerry characters
Most of these characters did not appear in all of the movies . Contents ( hide ) 1 Main characters 1.1 Tom Cat and Jerry Mouse 2 Hanna - Barbera era 2.1 Spike
and Tyke 2.2 Butch 2.3 Toodles Galore 2.4 Mammy Two Shoes 2.5 Nibbles 2.6 Quacker 2.7 Cuckoo 2.8 Lightning 2.9 Topsy 2.10 Meathead 2.11 George and Joan 2.12
Jeannie and the Baby 2.13 The Ants 2.14 Guardian devils 2.15 Goldfish 2.16 Muscles 2.17 George ( cat ) 2.18 Fluff , Muff and Puff 2.19 Chérie 2.20 Toots 2.21
King of France 2.22 Mechano cat and Robot - Mouse 2.23 The St. Bernard 2.24 Eagle 2.25 Lion 2.26 Baby Woodpecker 2.27 Uncle Pecos 2.28 Radio 2.
</item 14>

<item 15>
List of Tom and Jerry characters
In Tom and Jerry : Spy Quest , they are seen working for Doctor Zin . They also make an appearance in Tom and Jerry : Willy Wonka and the Chocolate Factory .
They were named after the Warner Bros. 1943 short Tin Pan Alley Cats . Tin is voiced by Greg Ellis , Pan by Jess Harnell and Alley by Richard McGonagle . Butch
( dog ) ( edit ) Main article : Butch Dog ( Tex Avery ) Butch ( Originally known as Spike , until renamed as Butch to avoid confusion with Spike from the Tom
and Jerry cartoons ) is the name of another bulldog from Tex Avery 's shorts in the 1940s and 1950s . He was one of the main antagonists in Droopy shorts (
although he was replaced by Hanna - Barbera 's Spike in the 1980s ) and also had a series of his own . He appears in a number of movies e.g. Tom and Jerry and
the Wizard of Oz and Tom and Jerry : The Magic Ring . References ( edit ) Jump up ^ Deitch , Gene ( 2015 ) .
</item 15>

<item 16>
List of Tom and Jerry characters
Like many other early human characters , her face was never shown . Chuck Jones era ( edit ) The following characters were introduced in the theatrical shorts
that were produced by Chuck Jones in the 1960s . Tiny bulldog ( edit ) This nameless mouse - sized bulldog , designed similarly to Spike the Bulldog , is Jerry
's pet dog companion in only two shorts : The Cat 's Me - Ouch and Purr - Chance to Dream . His role is similar to Spike in cartoons such as The Bodyguard , Fit
To Be Tied , and Much Ado About Mousing , which is to defend Jerry against Tom . He is presumably the oldest son of Spike before Tyke , and this could be
identified by his looks and personality that is similar to his father Spike . Unlike Spike and Tyke he has a big bite ( similar to those of Looney Tunes '
Tasmanian Devil ) . Porpoise ( edit ) A shark who tries to eat Tom and Jerry . He appears in Cannery Rodent , Puss ' n ' Boats , Filet Meow and Surf - Bored Cat
.
</item 16>

<item 17>
List of Tom and Jerry characters
11 Gator Brothers 7.12 Stinky Jr . McWolf 7.13 Screwball Squirrel 7.14 Lightning Bolt the Super Squirrel 8 Tom and Jerry Tales 8.1 Morizzio 8.2 Princess 9 The
Tom and Jerry Show 9.1 Rick and Ginger 9.2 Napoleon 9.3 Hamster 9.4 Newt 9.5 Bot 9.6 Beatie and Hildie 9.7 The Detective 9.8 Dr. Bigby 9.9 Skid 10 Tom and Jerry
movies 10.1 Biff Buzzard and Buzz Blister 10.2 Tin , Pan and Alley 10.3 Butch ( dog ) 11 References Main characters ( edit ) Tom cat and Jerry Mouse ( edit )
Main articles : Tom Cat and Jerry Mouse Tom ( named `` Jasper '' in his debut appearance ) is a grey and white domestic shorthair cat . `` Tom '' is a generic
name for a male cat .
</item 17>

<item 18>
List of Tom and Jerry characters
`` Tom '' is a generic name for a male cat . He is usually but not always , portrayed as living a comfortable , or even pampered life , while Jerry ( named ``
Jinx '' in his debut appearance ) is a small , brown , house mouse who always lives in close proximity to Tom . Despite being very energetic , determined and
much larger , Tom is no match for Jerry 's wits . Jerry also possesses surprising strength for his size , approximately the equivalent of Tom 's , lifting items
such as anvils with relative ease and withstanding considerable impacts . Although cats typically chase mice to consume them , it is quite rare for Tom to
actually try to consume Jerry . Most of his attempts are just to torment or humiliate Jerry , sometimes in revenge , and sometimes to obtain a reward from a
human for catching Jerry . By the final `` fade - out '' of each cartoon , Jerry usually emerges triumphant , while Tom is shown as the loser . However , other
results may be reached . On rare occasions , Tom triumphs , usually when Jerry becomes the aggressor or when he pushes Tom a little too far .
</item 18>

<item 19>
List of Tom and Jerry characters
His bigger role was in Timid Tabby where he finally overcomes his fear . He also appeared in Tom and Jerry Kids where his fear seems to have re-instated even
though he pretended it has not ( his name was changed to Tim in that short ) . Fluff , Muff and Puff ( edit ) Fluff , Muff and Puff are a trio of brown , black
and orange kittens that first appeared in Heavenly Puss as adorable kittens - who were murdered by drowning - in a cameo role ( that happened in Tom 's dream )
. They also appeared in Triplet Trouble as cute but extremely mischievous kittens . They also appeared in The Tom and Jerry Show . Chérie ( edit ) Chérie is a
brown / grey female mouse who serves as Jerry 's love interest . She first appeared at the end of Springtime for Thomas , and then later in Smitten Kitten ,
Touché , Pussy Cat ! ( only cartoon where she has an identical twin ) , Tom and Chérie ( the first cartoon where she is named ) and The Mouse from H.U.N.G.E.R.
( as a ticking time bomb set by Tom ) .
</item 19>

<item 20>
List of Tom and Jerry characters
The creature 's color and species varies , in Cannery Rodent and Surf - Bored Cat it is a blue shark , while in Filet Meow and Puss ' n ' Boats it is a great
white shark . Porpoise also appeared in the Tom and Jerry Comedy Show episode A Connecticut mouse in King Arthur 's court . The Tom and Jerry Show ( edit ) The
following characters were introduced in the 1975 television series The Tom and Jerry Show . Broke ( edit ) A gopher that devours vegetables in Gopher Broke . He
appeared in the cartoon 's sequel The Son of Gopher Broke . He also appeared in Tom and Jerry Comedy Show . Robin Ho Ho and his Merry men ( edit ) A parody of
Robin Hood and his merry men , they appeared in Robin Ho Ho . They also appeared in Tom and Jerry : Robin Hood and His Merry Mouse . Sheriff of nottingham (
edit ) The primary antagonist in Robin Ho Ho and also in Tom and Jerry : Robin Hood and His Merry Mouse . He is based on the character from Robin Hood tales .
</item 20>
=== END ITEM id=b476a4cf67ae02ab ===

=== ITEM id=87f0dc74acac0cf6 ===
Gold sentences and facts:
Sentence 0: Bluebeard's Castle (Hungarian: A kékszakállú herceg vára ; literally: "The Blue-Bearded Duke's Castle") is a one-act opera by Hungarian composer Béla Bartók.
  Fact 0.0: Bluebeard's Castle is a one-act opera.
  Fact 0.1: Bluebeard's Castle is by Hungarian composer Béla Bartók.
  Fact 0.2: The Hungarian title of Bluebeard's Castle is A kékszakállú herceg vára.
  Fact 0.3: Literally, the Hungarian title means The Blue-Bearded Duke's Castle.
Sentence 1: Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.
  Fact 1.0: Agrippina (HWV 6) is an opera seria.
  Fact 1.1: Agrippina (HWV 6) has three acts.
  Fact 1.2: Agrippina (HWV 6) is by George Frideric Handel.
  Fact 1.3: Agrippina (HWV 6) has a libretto by Cardinal Vincenzo Grimani.

Retrieved items:
<item 1>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 1>

<item 2>
Lucrezia Borgia (play)
Lucrezia Borgia (French: "Lucrèce Borgia" ) is an 1833 play by the French writer Victor Hugo.

 It is a historical work portraying the Renaissance-era Italian aristocrat Lucrezia Borgia.

 The play (along with "Angelo, Tyrant of Padua") is believed to have been a major influence on Oscar Wilde's "The Duchess of Padua" (1891).
</item 2>

<item 3>
The Carp (opera)
The Carp is a one-act comic opera (styled "a whimsicality") with a libretto by Frank Desprez and music by Alfred Cellier.

 It was first produced at the Savoy Theatre from 13 February 1886 to 19 January 1887, as a companion piece to "The Mikado".

 It was then revived as companion to "Ruddigore" from 21 February 1887 to 5 November 1887.

 The piece also toured throughout 1888.
</item 3>

<item 4>
Armand Castelmary
Armand Castelmary, real name Comte Armand de Castan, born Toulouse 16 August 1834, died New York City 10 February 1897, was a French operatic bass.

 He created roles in three major premieres at the Paris Opera – Don Diego in "L'Africaine" by Meyerbeer (1865), the Monk in Verdi's "Don Carlos" (1867), and
Horatio in Ambroise Thomas's "Hamlet" (1868).

 Castelmary also appeared at opera houses in England and the United States, and died onstage at the Metropolitan Opera House, New York, during a performance of
"Martha" by Friedrich von Flotow.
</item 4>

<item 5>
Senza sangue
Senza sangue (Without blood) an opera in one act by Péter Eötvös with a libretto by Mari Mezei.

 It is based on the second part of the novel of the same name by Alessandro Baricco and is intended to be performed jointly with Béla Bartók's one-act
"Bluebeard's Castle".

 The concert première was given by the Cologne Philharmonic Orchestra on 1 May 2015.

 It was premièred in full on 15 May 2016 at the Festival d'Avignon.

 It is his tenth opera.

 Anne Sofie von Otter, who gave the New York première with the New York Philharmonic, said: "“The piece is not at all easy for the two singers... [It’s] hard to
find the pitch; you have to work it into the voice, unless of course you happen to have perfect pitch, which I don’t."
</item 5>

<item 6>
Daphne (opera)
Daphne, Op.

82, is an opera in one act by Richard Strauss, subtitled "Bucolic Tragedy in One Act".

 The German libretto was by Joseph Gregor.

 The opera is based loosely on the mythological figure Daphne from Ovid's "Metamorphoses" and includes elements taken from "The Bacchae" by Euripides.

 The opera premiered at the Semperoper in Dresden on 15 October 1938, originally intended as a double bill with Strauss' "Friedenstag", but as the scale of
"Daphne" grew, that idea was abandoned.

 The conductor of the first performance was Karl Böhm, to whom the opera was dedicated.
</item 6>

<item 7>
Bluebeard's Castle
Bluebeard's Castle (Hungarian: A kékszakállú herceg vára ; literally: "The Blue-Bearded Duke's Castle") is a one-act opera by Hungarian composer Béla Bartók.

 The libretto was written by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by
Charles Perrault.

 The opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard ("Kékszakállú "), and his new wife Judith ("Judit " );
the two have just eloped and Judith is coming home to Bluebeard's castle for the first time.
</item 7>

<item 8>
Bernhard Bötel
His stage repertoire included Belmonte in Wolfgang Amadeus Mozart's "Die Entführung aus dem Serail", Chapelou in Adolphe Adam's "Le postillon de Lonjumeau",
Count Almaviva in Gioachino Rossini's "The Barber of Seville", Daniel in Franz Lehár's "The Merry Widow", the Duke of Mantua in Giuseppe Verdi's "Rigoletto",
Gabriel von Eisenstein in Johann Strauss II's "Die Fledermaus", Indigo in Strauss' "Indigo und die vierzig Räuber", Jeník in Bedřich Smetana's "The Bartered
Bride", Paolino in Domenico Cimarosa's "Il matrimonio segreto", Pâris in Jacques Offenbach's "La belle Hélène", Pietro in Franz von Suppé's "Boccaccio", and
Wilhelm Meister in Ambroise Thomas' "Mignon".
</item 8>

<item 9>
The Heiress (1786 play)
The Heiress is a comedy play by the British playwright and soldier John Burgoyne.

 The play debuted at the Drury Lane Theatre on 14 January 1786.

 It concerns the engagement of Lord Gayville to Miss Alscrip, a fashionable woman he believes to be an heiress.

 Gayville later discovers that the woman who really stands to inherit the fortune is his true love Miss Clifford.

 The play was an enormous success, running for 31 performances in its initial season and being revived again the following year.

 The play was initially anonymous, but Burgoyne was soon widely reported to be the author and he acknowledged this after the play's debut.
</item 9>

<item 10>
The Colleen Bawn
The Colleen Bawn, or The Brides of Garryowen is a melodramatic play written by Irish playwright Dion Boucicault.

 It was first performed at Miss Laura Keene's Theatre, New York, on 27 March 1860 with Laura Keene playing Anne Chute and Boucicault playing Myles na Coppaleen.

 It was most recently performed in Dublin at the Project Arts Centre in July and August 2010.

 Several film versions have also been made.
</item 10>

<item 11>
The City Heiress
The City Heiress is a play by Aphra Behn produced in 1682.

 The play conforms to the general rules of Restoration comedy, but it also keeps Behn's own highly Royalist political point of view.
</item 11>

<item 12>
At the Boar's Head
At the Boar's Head is an opera in one act by the English composer Gustav Holst, his op. 42.

 Holst himself described the work as "A Musical Interlude in One Act".

 The libretto, by the composer himself, is based on Shakespeare's "Henry IV, Part 1" and "Henry IV, Part 2".
</item 12>

<item 13>
Orfeo ed Euridice
Orfeo ed Euridice (French version: Orphée et Eurydice ; English: "Orpheus and Eurydice") is an opera composed by Christoph Willibald Gluck based on the myth of
Orpheus, set to a libretto by Ranieri de' Calzabigi.

 It belongs to the genre of the "azione teatrale", meaning an opera on a mythological subject with choruses and dancing.

 The piece was first performed at the Burgtheater in Vienna on 5 October 1762 in the presence of Empress Maria Theresa.

 "Orfeo ed Euridice" is the first of Gluck's "reform" operas, in which he attempted to replace the abstruse plots and overly complex music of "opera seria" with
a "noble simplicity" in both the music and the drama.
</item 13>

<item 14>
L'Arlésienne (Bizet)
Georges Bizet composed L'Arlésienne as incidental music to Alphonse Daudet's play of the same name, usually translated as "The Girl from Arles".

 It was first performed on 1 October 1872 at the Vaudeville Theatre (now a cinema known as the Gaumont Opéra).

 Bizet's music consists of 27 numbers (some only a few bars) for voice, chorus, and small orchestra, ranging from short solos to longer entr'actes. Bizet
himself played the harmonium backstage at the premiere performance.
</item 14>

<item 15>
Paride ed Elena
Paride ed Elena (] ; "Paris and Helen") is an opera by Christoph Willibald Gluck.

 It is the third of Gluck's so-called reform operas for Vienna, following "Alceste" and "Orfeo ed Euridice", and the least often performed of the three.

 Like its predecessors, the libretto was written by Ranieri de' Calzabigi.

 The opera tells the story of the events between the Judgment of Paris and the flight of Paris and Helen to Troy.

 It was premiered at the Burgtheater in Vienna on 3 November 1770.
</item 15>

<item 16>
Arlecchino (opera)
Arlecchino, "oder Die Fenster" ("Harlequin, or The Windows", is a one-act opera with spoken dialog by Ferruccio Busoni, with a libretto in German, composed in
1913.

 He completed the music for the opera while living in Zurich in 1916.

 It is a number opera written in neo-classical style and includes ironic allusions to operatic conventions and situations typical of the late 18th and early
19th centuries.

 It even includes a parody of a duel.
</item 16>

<item 17>
Agrippina (opera)
Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.

 Composed for the 1709–10 Venice "Carnevale" season, the opera tells the story of Agrippina, the mother of Nero, as she plots the downfall of the Roman Emperor
Claudius and the installation of her son as emperor.

 Grimani's libretto, considered one of the best that Handel set, is an "anti-heroic satirical comedy", full of topical political allusions.

 Some analysts believe that it reflects Grimani's political and diplomatic rivalry with Pope Clement XI.
</item 17>

<item 18>
The Padlock
The Padlock is a two-act 'afterpiece' opera by Charles Dibdin.

 The text was by Isaac Bickerstaffe.

 It debuted in 1768 at the Drury Lane Theatre in London as a companion piece to "The Earl of Warwick".

 It partnered other plays before a run of six performances in tandem with "The Fatal Discovery" by John Home.

 "The Padlock" was a success, largely due to Dibdin's portrayal of Mungo, a blackface caricature of a black servant from the West Indies.

 The company took the production to the United States the next year, where a portrayal by Lewis Hallam, Jr. as Mungo met with even greater accolades.

 The libretto was first published in London in 1768 (?)

 and in Dublin in 1775.

 The play remained in regular circulation in the U.S. as late as 1843.

 It was revived by the Old Vic Company in London and on tour in the UK in 1979 in a new orchestration by Don Fraser and played in a double-bill with Garrick's
"Miss In Her Teens".
</item 18>

<item 19>
Romolo ed Ersilia (Hasse)
Romolo ed Ersilia is an opera in three acts composed by Johann Adolph Hasse to an Italian-language libretto by Pietro Metastasio.

 The opera was commissioned by Empress Maria Theresa to celebrate the marriage of her son Leopold to Maria Luisa of Spain.

 The opera was first performed on 6 August 1765, the day after their wedding, in the court theatre of the Imperial Palace in Innsbruck.

 The opera received its first performance in modern times in 2011 during the Innsbruck Festival of Early Music.
</item 19>

<item 20>
Das geheime Königreich
Das geheime Königreich ("The Secret Kingdom") is an opera in one act with words and music by Ernst Krenek, his Op.

 50 and the second of three one-acters (with "Der Diktator" and "Schwergewicht, oder Die Ehre der Nation") which premiered on 6 May 1928 at the Hessisches
Staatstheater Wiesbaden as part of the Mai-Festwoche Wiesbaden.

 It is subtitled "Märchenoper in 1 Akt " (fairy-tale opera in one act) and has been called a satirical fairy-tale opera.
</item 20>
=== END ITEM id=87f0dc74acac0cf6 ===
