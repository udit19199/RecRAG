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

=== ITEM id=54cfd8c90c6e4f01 ===
Gold sentences and facts:
Sentence 0: Late in the 20th century , lithium became an important component of battery electrolytes and electrodes , because of its high electrode potential . Because of its low atomic mass , it has a high charge - and power - to - weight ratio . A typical lithium - ion battery can generate approximately 3 volts per cell , compared with 2.1 volts for lead - acid or 1.5 volts for zinc - carbon cells . Lithium - ion batteries , which are rechargeable and have a high energy density , should not be confused with lithium batteries , which are disposable ( primary ) batteries with lithium or its compounds as the anode . Other rechargeable batteries that use lithium include the lithium - ion polymer battery , lithium iron phosphate battery , and the nanowire battery .
  Fact 0.0: Late in the 20th century, lithium became an important component of battery electrolytes.
  Fact 0.1: Late in the 20th century, lithium became an important component of battery electrodes.
  Fact 0.2: Lithium became an important battery component because of its high electrode potential.
  Fact 0.3: Lithium has a low atomic mass.
  Fact 0.4: Because of its low atomic mass, lithium has a high charge-to-weight ratio.
  Fact 0.5: Because of its low atomic mass, lithium has a high power-to-weight ratio.
  Fact 0.6: A typical lithium-ion battery can generate approximately 3 volts per cell.
  Fact 0.7: Lead-acid batteries generate 2.1 volts.
  Fact 0.8: Zinc-carbon cells generate 1.5 volts.
  Fact 0.9: Lithium-ion batteries are rechargeable.
  Fact 0.10: Lithium-ion batteries have a high energy density.
  Fact 0.11: Lithium-ion batteries should not be confused with lithium batteries.
  Fact 0.12: Lithium batteries are disposable (primary) batteries.
  Fact 0.13: Lithium batteries have lithium or its compounds as the anode.
  Fact 0.14: Other rechargeable batteries that use lithium include the lithium-ion polymer battery.
  Fact 0.15: Other rechargeable batteries that use lithium include the lithium iron phosphate battery.
  Fact 0.16: Other rechargeable batteries that use lithium include the nanowire battery.
Sentence 1: Lithium and its compounds have several industrial applications , including heat - resistant glass and ceramics , lithium grease lubricants , flux additives for iron , steel and aluminium production , lithium batteries , and lithium - ion batteries . These uses consume more than three quarters of lithium production .
  Fact 1.0: Lithium and its compounds have several industrial applications.
  Fact 1.1: Lithium and its compounds are used in heat-resistant glass and ceramics.
  Fact 1.2: Lithium and its compounds are used in lithium grease lubricants.
  Fact 1.3: Lithium and its compounds are used as flux additives for iron, steel and aluminium production.
  Fact 1.4: Lithium and its compounds are used in lithium batteries.
  Fact 1.5: Lithium and its compounds are used in lithium-ion batteries.
  Fact 1.6: These uses consume more than three quarters of lithium production.

Retrieved items:
<item 1>
Lithium
The stockpiled lithium was depleted in lithium - 6 by 75 % , which was enough to affect the measured atomic weight of lithium in many standardized chemicals ,
and even the atomic weight of lithium in some `` natural sources '' of lithium ion which had been `` contaminated '' by lithium salts discharged from isotope
separation facilities , which had found its way into ground water . Lithium was used to decrease the melting temperature of glass and to improve the melting
behavior of aluminium oxide when using the Hall - Héroult process . These two uses dominated the market until the middle of the 1990s . After the end of the
nuclear arms race , the demand for lithium decreased and the sale of Department of Energy stockpiles on the open market further reduced prices . In the mid
1990s , several companies started to extract lithium from brine which proved to be a less expensive than underground or open - pit mining . Most of the mines
closed or shifted their focus to other materials because only the ore from zoned pegmatites could be mined for a competitive price . For example , the US mines
near Kings Mountain , North Carolina closed before the beginning of the 21st century .
</item 1>

<item 2>
Lithium
When cut open , it exhibits a metallic luster , but moist air corrodes it quickly to a dull silvery gray , then black tarnish . It never occurs freely in nature
, but only in ( usually ionic ) compounds , such as pegmatitic minerals which were once the main source of lithium . Due to its solubility as an ion , it is
present in ocean water and is commonly obtained from brines . Lithium metal is isolated electrolytically from a mixture of lithium chloride and potassium
chloride . The nucleus of the lithium atom verges on instability , since the two stable lithium isotopes found in nature have among the lowest binding energies
per nucleon of all stable nuclides . Because of its relative nuclear instability , lithium is less common in the solar system than 25 of the first 32 chemical
elements even though its nuclei are very light : it is an exception to the trend that heavier nuclei are less common . For related reasons , lithium has
important uses in nuclear physics . The transmutation of lithium atoms to helium in 1932 was the first fully man - made nuclear reaction , and lithium deuteride
serves as a fusion fuel in staged thermonuclear weapons .
</item 2>

<item 3>
Lithium
Extraction ( edit ) Lithium salts are extracted from water in mineral springs , brine pools , and brine deposits . Lithium is present in seawater , but
commercially viable methods of extraction have yet to be developed . Another potential source of lithium is the leachates of geothermal wells , which are
carried to the surface . Recovery of lithium has been demonstrated in the field ; the lithium is separated by simple filtration . The process and environmental
costs are primarily those of the already - operating well ; net environmental impacts may thus be positive . Uses ( edit ) Estimates of global lithium uses in
2015 Ceramics and glass ( 32 % ) Batteries ( 35 % ) Lubricating greases ( 9 % ) Continuous casting ( 5 % ) Air treatment ( 5 % ) Polymers ( 4 % ) Primary
aluminum production ( 1 % ) Pharmaceuticals ( < 1 % ) Other ( 9 % ) Ceramics and glass ( edit ) Lithium oxide is widely used as a flux for processing silica ,
reducing the melting point and viscosity of the material and leading to glazes with improved physical properties including low coefficients of thermal expansion
.
</item 3>

<item 4>
Lithium
Worldwide , this is one of the largest use for lithium compounds . Glazes containing lithium oxides are used for ovenware . Lithium carbonate ( Li CO ) is
generally used in this application because it converts to the oxide upon heating . Electrical and electronics ( edit ) Late in the 20th century , lithium became
an important component of battery electrolytes and electrodes , because of its high electrode potential . Because of its low atomic mass , it has a high charge
- and power - to - weight ratio . A typical lithium - ion battery can generate approximately 3 volts per cell , compared with 2.1 volts for lead - acid or 1.5
volts for zinc - carbon cells . Lithium - ion batteries , which are rechargeable and have a high energy density , should not be confused with lithium batteries
, which are disposable ( primary ) batteries with lithium or its compounds as the anode . Other rechargeable batteries that use lithium include the lithium -
ion polymer battery , lithium iron phosphate battery , and the nanowire battery . Lubricating greases ( edit ) Main article : Lithium grease The third most
common use of lithium is in greases .
</item 4>

<item 5>
Lithium
LiClO LiClO LiCoO LiF LiH LiI LiIO Li IrO Li MoO LiNH Li NH LiN Li N LiNO LiNO LiNbO LiOH LiO Li O Li O LiPF Li PtO Li Po Li RuO Li S Li SO Li SO Li SiO LiTaO
Li TiO Organic 12 - hydroxystearate acetate aspartate citrate diisopropylamide orotate succinate stearate organolithiums Minerals Amblygonite Elbaite Eucryptite
Jadarite Lepidolite Lithiophilite Petalite Pezzottaite Saliotite Spodumene Sugilite Tourmaline Zabuyelite Zinnwaldite LCCN : sh85077577 GND : 4036037 - 4 BNF :
cb119338639 ( data ) NDL : 00569575 BNE : XX531331 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Lithium&oldid=819518707 '' Categories : Lithium
Alkali metals Chemical elements Reducing agents Hidden categories : Webarchive template wayback links Wikipedia articles needing page
</item 5>

<item 6>
Lithium
Many other lithium compounds are used as reagents to prepare organic compounds . Some popular compounds include lithium aluminium hydride ( LiAlH ) , lithium
triethylborohydride , n - Butyllithium and tert - butyllithium are commonly used as extremely strong bases called superbase . Military applications ( edit )
Metallic lithium and its complex hydrides , such as Li ( AlH ) , are used as high - energy additives to rocket propellants . Lithium aluminum hydride can also
be used by itself as a solid fuel . The launch of a torpedo using lithium as fuel The Mark 50 torpedo stored chemical energy propulsion system ( SCEPS ) uses a
small tank of sulfur hexafluoride gas , which is sprayed over a block of solid lithium . The reaction generates heat , creating steam to propel the torpedo in a
closed Rankine cycle . Lithium hydride containing lithium - 6 is used in thermonuclear weapons , where it serves as fuel for the fusion stage of the bomb .
Nuclear ( edit ) Lithium - 6 is valued as a source material for tritium production and as a neutron absorber in nuclear fusion .
</item 6>

<item 7>
Lithium
000,000 Portugal 200 60,000 N / A Russia - - 1,000,000 Serbia - - 1,000,000 United States 38,000 6,900,000 Zimbabwe 900 23,000 100,000 + World total 32,500
14,000,000 46,900,000 See also : Lithium minerals Although lithium is widely distributed on Earth , it does not naturally occur in elemental form due to its
high reactivity . The total lithium content of seawater is very large and is estimated as 230 billion tonnes , where the element exists at a relatively constant
concentration of 0.14 to 0.25 parts per million ( ppm ) , or 25 micromolar ; higher concentrations approaching 7 ppm are found near hydrothermal vents .
Estimates for the Earth 's crustal content range from 20 to 70 ppm by weight . In keeping with its name , lithium forms a minor part of igneous rocks , with the
largest concentrations in granites . Granitic pegmatites also provide the greatest abundance of lithium - containing minerals , with spodumene and petalite
being the most commercially viable sources .
</item 7>

<item 8>
Lithium
We are not aware of any discoveries of lithium , ' he said . '' Lithia ( `` lithium brine '' ) is associated with tin mining areas in Cornwall , England and an
evaluation project from 400 - metre deep test boreholes is under consideration . If successful the hot brines will also provide geothermal energy to power the
lithium extraction and refining process . Biological ( edit ) Lithium is found in trace amount in numerous plants , plankton , and invertebrates , at
concentrations of 69 to 5,760 parts per billion ( ppb ) . In vertebrates the concentration is slightly lower , and nearly all vertebrate tissue and body fluids
contain lithium ranging from 21 to 763 ppb . Marine organisms tend to bioaccumulate lithium more than terrestrial organisms . Whether lithium has a
physiological role in any of these organisms is unknown . History ( edit ) Johan August Arfwedson is credited with the discovery of lithium in 1817 Petalite (
LiAlSi O ) was discovered in 1800 by the Brazilian chemist and statesman José Bonifácio de Andrada e Silva in a mine on the island of Utö , Sweden .
</item 8>

<item 9>
Lithium
Alloys of the metal with aluminium , cadmium , copper and manganese are used to make high - performance aircraft parts ( see also Lithium - aluminium alloys ) .
Silicon nano - welding ( edit ) Lithium has been found effective in assisting the perfection of silicon nano - welds in electronic components for electric
batteries and other devices . Other chemical and industrial uses ( edit ) Lithium use in flares and pyrotechnics is due to its rose - red flame . Pyrotechnics (
edit ) Lithium compounds are used as pyrotechnic colorants and oxidizers in red fireworks and flares . Air purification ( edit ) Lithium chloride and lithium
bromide are hygroscopic and are used as desiccants for gas streams . Lithium hydroxide and lithium peroxide are the salts most used in confined areas , such as
aboard spacecraft and submarines , for carbon dioxide removal and air purification . Lithium hydroxide absorbs carbon dioxide from the air by forming lithium
carbonate , and is preferred over other alkaline hydroxides for its low weight .
</item 9>

<item 10>
Lithium
1 Pyrotechnics 5.6. 2 Air purification 5.6. 3 Optics 5.6. 4 Organic and polymer chemistry 5.6. 5 Military applications 5.7 Nuclear 5.8 Medicine 6 Biological
role 7 Precautions 7.1 Regulation 8 See also 9 Notes 10 References 11 External links Properties ( edit ) Atomic and physical ( edit ) Lithium ingots with a thin
layer of black nitride tarnish Like the other alkali metals , lithium has a single valence electron that is easily given up to form a cation . Because of this ,
lithium is a good conductor of heat and electricity as well as a highly reactive element , though it is the least reactive of the alkali metals . Lithium 's low
reactivity is due to the proximity of its valence electron to its nucleus ( the remaining two electrons are in the 1s orbital , much lower in energy , and do
not participate in chemical bonds ) . Lithium metal is soft enough to be cut with a knife .
</item 10>

<item 11>
Lithium
Another significant mineral of lithium is lepidolite . A newer source for lithium is hectorite clay , the only active development of which is through the
Western Lithium Corporation in the United States . At 20 mg lithium per kg of Earth 's crust , lithium is the 25th most abundant element . According to the
Handbook of Lithium and Natural Calcium , `` Lithium is a comparatively rare element , although it is found in many rocks and some brines , but always in very
low concentrations . There are a fairly large number of both lithium mineral and brine deposits but only comparatively few of them are of actual or potential
commercial value . Many are very small , others are too low in grade . '' The US Geological Survey estimates that in 2010 , Chile had the largest reserves by
far ( 7.5 million tonnes ) and the highest annual production ( 8,800 tonnes ) . One of the largest reserve bases of lithium is in the Salar de Uyuni area of
Bolivia , which has 5.4 million tonnes . Other major suppliers include Australia , Argentina and China .
</item 11>

<item 12>
Lithium
Internal shorts from manufacturing defect or physical damage can lead to spontaneous thermal runaway . See also ( edit ) Dilithium List of countries by lithium
production Lithium as an investment Lithium compounds Lithium ( medication ) Lithium soap Lithium - ion battery Lithium -- air battery Books View or order
collections of articles Lithium Period 2 elements Alkali metals Chemical elements ( sorted alphabetically ) Chemical elements ( sorted by number ) Portals
Access related topics Chemistry portal Find out more on Wikipedia 's Sister projects Media from Commons Definitions from Wiktionary Textbooks from Wikibooks
Learning resources from Wikiversity Notes ( edit ) ^ Jump up to : Apendixes Archived 6 November 2011 at the Wayback Machine ... By USGS definitions , the
reserve base `` may encompass those parts of the resources that have a reasonable potential for becoming economically available within planning horizons beyond
those that assume proven technology and current economics . The reserve base includes those resources that are currently economic ( reserves ) , marginally
economic ( marginal reserves ) , and some of those that are currently subeconomic ( subeconomic resources ) . ''
</item 12>

<item 13>
Lithium
Lithium hydroxide is a strong base and , when heated with a fat , produces a soap made of lithium stearate . Lithium soap has the ability to thicken oils , and
it is used to manufacture all - purpose , high - temperature lubricating greases . Metallurgy ( edit ) Lithium ( e.g. as lithium carbonate ) is used as an
additive to continuous casting mould flux slags where it increases fluidity , a use which accounts for 5 % of global lithium use ( 2011 ) . Lithium compounds
are also used as additives ( fluxes ) to foundry sand for iron casting to reduce veining . Lithium ( as lithium fluoride ) is used as an additive to aluminium
smelters ( Hall -- Héroult process ) , reducing melting temperature and increasing electrical resistance , a use which accounts for 3 % of production ( 2011 ) .
When used as a flux for welding or soldering , metallic lithium promotes the fusing of metals during the process and eliminates the forming of oxides by
absorbing impurities .
</item 13>

<item 14>
Lithium
10 11 12 13 14 15 16 17 18 He Li Be O Ne Na Mg Al Si Cl Ar Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr 5 Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te Xe
6 Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn 7 Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh
Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og Alkali metal Alkaline earth metal Lanthanide Actinide Transition metal Post - ​ transition metal Metalloid Polyatomic nonmetal
Diatomic nonmetal Noble gas Unknown chemical properties Lithium compounds Inorganic LiAlCl LiAlH LiAlO LiBF LiBH LiBO LiB O Li B O LiBr Li CO Li C LiCl LiClO
LiClO LiClO LiCoO LiF LiH LiI LiIO Li
</item 14>

<item 15>
Lithium
However , it was not until 1817 that Johan August Arfwedson , then working in the laboratory of the chemist Jöns Jakob Berzelius , detected the presence of a
new element while analyzing petalite ore . This element formed compounds similar to those of sodium and potassium , though its carbonate and hydroxide were less
soluble in water and more alkaline . Berzelius gave the alkaline material the name `` lithion / lithina '' , from the Greek word λιθoς ( transliterated as
lithos , meaning `` stone '' ) , to reflect its discovery in a solid mineral , as opposed to potassium , which had been discovered in plant ashes , and sodium ,
which was known partly for its high abundance in animal blood . He named the metal inside the material `` lithium '' . Arfwedson later showed that this same
element was present in the minerals spodumene and lepidolite . In 1818 , Christian Gmelin was the first to observe that lithium salts give a bright red color to
flame . However , both Arfwedson and Gmelin tried and failed to isolate the pure element from its salts .
</item 15>

<item 16>
Lithium
2 10 cm / mol ( 298 K ) Young 's modulus 4.9 GPa Shear modulus 4.2 GPa Bulk modulus 11 GPa Mohs hardness 0.6 Brinell hardness 5 MPa CAS Number 7439 - 93 - 2
History Discovery Johan August Arfwedson ( 1817 ) First isolation William Thomas Brande ( 1821 ) Main isotopes of lithium Isotope Abundance Half - life ( t )
Decay mode Product Li 5 % stable Li 95 % stable Li content may be as low as 3.75 % in natural samples . Li would therefore have a content of up to 96.25 % .
view talk references in Wikidata Lithium ( from Greek : λίθος , translit . lithos , lit . ' stone ' ) is a chemical element with symbol Li and atomic number 3 .
It is a soft , silvery - white alkali metal . Under standard conditions , it is the lightest metal and the lightest solid element . Like all alkali metals ,
lithium is highly reactive and flammable , and is stored in mineral oil .
</item 16>

<item 17>
Lithium
The development of lithium ion batteries increased the demand for lithium and became the dominant use in 2007 . With the surge of lithium demand in batteries in
the 2000s , new companies have expanded brine extraction efforts to meet the rising demand . Production ( edit ) Satellite images of the Salar del Hombre Muerto
, Argentina ( left ) , and Uyuni , Bolivia ( right ) , salt flats that are rich in lithium . The lithium - rich brine is concentrated by pumping it into solar
evaporation ponds ( visible in the left image ) . World production trend of lithium Lithium production has greatly increased since the end of World War II . The
metal is separated from other elements in igneous minerals . The metal is produced through electrolysis from a mixture of fused 55 % lithium chloride and 45 %
potassium chloride at about 450 ° C . As of 2015 , most of the world 's lithium production is in South America , where lithium - containing brine is extracted
from underground pools and concentrated by solar evaporation . The standard extraction technique is to evaporate water from brine . Each batch takes from 18 to
24 months .
</item 17>

<item 18>
Lithium
Lithium - wikipedia Lithium Jump to : navigation , search This article is about the chemical element . For the use of lithium as a medication , see Lithium (
medication ) . For other uses , see Lithium ( disambiguation ) . It has been suggested that Lithium as an investment be merged into this article . ( Discuss )
Proposed since June 2017 . Lithium , Li Lithium floating in oil General properties Pronunciation / ˈlɪθiəm / ​ ( LI - thee - əm ) Appearance silvery - white
Standard atomic weight ( A ) ( 7000693800000000000 ♠ 6.938 , 7000699700000000000 ♠ 6.997 ) conventional : 7000694000000000000 ♠ 6.94 Lithium in the periodic
table Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium Silicon Phosphorus Sulfur Chlorine Argon Potassium
Calcium Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton Rubidium
</item 18>

<item 19>
Lithium
Evidence now appears to be sufficient to accept lithium as essential ; a provisional RDA of 1,000 μg / day is suggested for a 70 kg adult . Precautions ( edit )
NFPA 704 fire diamond Fire diamond hazard sign for lithium metal Lithium is corrosive and requires special handling to avoid skin contact . Breathing lithium
dust or lithium compounds ( which are often alkaline ) initially irritate the nose and throat , while higher exposure can cause a buildup of fluid in the lungs
, leading to pulmonary edema . The metal itself is a handling hazard because contact with moisture produces the caustic lithium hydroxide . Lithium is safely
stored in non-reactive compounds such as naphtha . Regulation ( edit ) Some jurisdictions limit the sale of lithium batteries , which are the most readily
available source of lithium for ordinary consumers . Lithium can be used to reduce pseudoephedrine and ephedrine to methamphetamine in the Birch reduction
method , which employs solutions of alkali metals dissolved in anhydrous ammonia .
</item 19>

<item 20>
Lithium
As with all alkali metals , lithium fires are difficult to extinguish , requiring dry powder fire extinguishers ( Class D type ) . Lithium is one of the few
metals that react with nitrogen under normal conditions . Lithium has a diagonal relationship with magnesium , an element of similar atomic and ionic radius .
Chemical resemblances between the two metals include the formation of a nitride by reaction with N , the formation of an oxide ( Li 2O ) and peroxide ( Li 2O 2
) when burnt in O , salts with similar solubilities , and thermal instability of the carbonates and nitrides . The metal reacts with hydrogen gas at high
temperatures to produce lithium hydride ( LiH ) . Other known binary compounds include halides ( LiF , LiCl , LiBr , LiI ) , sulfide ( Li 2S ) , superoxide (
LiO 2 ) , and carbide ( Li 2 ) . Many other inorganic compounds are known in which lithium combines with anions to form salts : borates , amides , carbonate ,
nitrate , or borohydride ( LiBH 4 ) .
</item 20>
=== END ITEM id=54cfd8c90c6e4f01 ===

=== ITEM id=f5d20993ef18644a ===
Gold sentences and facts:
Sentence 0: Adam Fox (1883 – 1977), Canon, was the Dean of Divinity at Magdalen College, Oxford.
  Fact 0.0: Adam Fox lived from 1883 to 1977.
  Fact 0.1: Adam Fox was a Canon.
  Fact 0.2: Adam Fox was the Dean of Divinity at Magdalen College, Oxford.
Sentence 1:  He was one of the first members of the "Inklings", a literary group which also included C.S. Lewis and J.R.R. Tolkien.
  Fact 1.0: Adam Fox was one of the first members of the Inklings.
  Fact 1.1: The Inklings was a literary group.
  Fact 1.2: The Inklings also included C.S. Lewis.
  Fact 1.3: The Inklings also included J.R.R. Tolkien.
Sentence 2: The Inklings was an informal literary discussion group associated with the University of Oxford, England, for nearly two decades between the early 1930s and late 1949.
  Fact 2.0: The Inklings was an informal literary discussion group.
  Fact 2.1: The Inklings was associated with the University of Oxford, England.
  Fact 2.2: The Inklings lasted for nearly two decades.
  Fact 2.3: The Inklings operated between the early 1930s and late 1949.

Retrieved items:
<item 1>
Charles Leslie Wrenn
Charles Leslie Wrenn (1895–1969) was a British scholar.

 He became Rawlinson and Bosworth Professor of Anglo-Saxon at the University of Oxford in 1945, the successor in the chair of J.R.R. Tolkien, and held the
position until 1963.

 Wrenn was a Fellow of Pembroke College, Oxford.

 He was also a member of the Oxford literary discussion group known as the "Inklings", which included C. S. Lewis and Tolkien.

 Some of the work published by Wrenn includes "The English Language" (1949), "A Study of Old English Literature" (1967)"," and "An Old English Grammar," written
with Randolph Quirk (1955, rev. 1957).

 His literary interests were primarily comparative literature and later poets including T. S. Elliot.
</item 1>

<item 2>
Lionel Snell
Ramsey Dukes is the current and most well-known pen name of Lionel Snell, a contemporary English magician, publisher and author on magic and philosophy.

 He has also under the pen names Lemuel Johnston.

 Angerford and Lea, Adamai Philotunus and Per Anum Ad Astra.

 His regular satirical column "The Satanist's Diary" was published in the magazine "Aquarian Arrow" during the 1980s and early 1990s under the pen name The Hon
Hugo C StJ l'Estrange and included a multitude of other pen names as contributors.
</item 2>

<item 3>
The entries profile writers, artists, scholars, and public figures across literature, journalism, film, and politics. Highlights include Thomas Merton, the
Catholic monk and writer honored by a peace award and studied by an international society; W. Somerset Maugham, whose namesake prize supports young writers’
travel; and notable authors such as Mencken, Orwell, Updike, Malamud, Chatwin, and Gass. Other topics include literary awards, bibliographies, influential
editors, Camb
</item 3>

<item 4>
Andrew Benjamin
Andrew Benjamin (born 1952, Australia) is an Australian philosopher.

 Currently he holds two academic posts: Distinguished Professor of Philosophy and the Humanities at Kingston University, London and Professor of Philosophy and
Jewish Thought in the Department of Philosophy and the Australian Centre for Jewish Civilization at Monash University, Melbourne, Australia.

 Benjamin first came to critical attention with his writings in continental philosophy, writing articles and editing books on the thinking of Martin Heidegger,
Theodor Adorno, Walter Benjamin, Julia Kristeva and Jean-François Lyotard.

 Benjamin has become involved in the field of architecture, to the extent that he has also taught in various schools of architecture in UK, US and Australia.
</item 4>

<item 5>
James F. Light
James F. Light was an American literary scholar, university vice president, and provost.

 During his academic career, he helped revive the works of satirist Nathanael West, with the first book length critical study of his work, "Nathanael West: An
Interpretive Study", (Northwestern Univ.

 Press, 1961).

 He was also the leading authority on John William De Forest, the early American realist whose work he critiqued in "John William De Forest" (Twayne Pub.,
1965), and he wrote extensively on J. D. Salinger, Robert Penn Warren and others.
</item 5>

<item 6>
Inklings
The Inklings was an informal literary discussion group associated with the University of Oxford, England, for nearly two decades between the early 1930s and
late 1949.

 The Inklings were literary enthusiasts who praised the value of narrative in fiction and encouraged the writing of fantasy.
</item 6>

<item 7>
Adam Fox
Adam Fox (1883 – 1977), Canon, was the Dean of Divinity at Magdalen College, Oxford.

 He was one of the first members of the "Inklings", a literary group which also included C.S. Lewis and J.R.R. Tolkien.

 Between 1938 and 1942 he was Professor of Poetry.

 Later he became Canon of Westminster Abbey and he is buried there in Poet's Corner.

 He was also Warden (Headmaster) of the famous Radley College.
</item 7>

<item 8>
Julie Rivkin
Julie H. Rivkin (born 1952) is an American literary critic and professor of English at Connecticut College since 1982.

 She is best known for her publications on literary theory and Henry James, and has published several works on both subjects.

 Rivkin received her B.A. and PhD from Yale University and is currently the Associate Dean of Faculty at Connecticut College, a member of the Modern Language
Association, and Vice President of the Henry James Society.

 Her other specializations include American literature and gender studies (publisher of the "Henry James Review").
</item 8>

<item 9>
The entries profile scholars, writers, artists, and literary groups. Wale Adebanwi became Oxford’s first Black African Rhodes Professor. Naturalist Witmer Stone
led major ornithological organizations, worked at Philadelphia’s Academy of Natural Sciences, and wrote landmark works on New Jersey plants and Cape May birds.
Oxford’s Inklings included Colin Hardie, Charles Leslie Wrenn, Adam Fox, and Roger Lancelyn Green; Bolton’s Eagle Street College celebrated Walt Whitman. Other
figures include R
</item 9>

<item 10>
Simon Bloom
Simon Bloom is a series of young adult novels by Michael Reisman.

 Set in the fictional town of Lawnville, New Jersey, it is about a boy who finds a book that lets him control the laws of physics.

 The first of the books was optioned by Universal Pictures after a bidding war over the manuscript.
</item 10>

<item 11>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 11>

<item 12>
Litbits
Litbits is a literary discussion radio programme and podcast, hosted by academic Adam Smyth and literary journalist James Kidd.

 Guests on the programme have included Polly Russell, Paul Myerscough, Alex von Tunzelmann, Samantha Ellis, Jonathan Beckman, Hallie Rubenhold, Steve Rose, Joe
Brooker, Dennis Duncan, Dinah Roe, Giles Milton and Liane Strauss.

 Subjects covered include Rooms and Procrastination.
</item 12>

<item 13>
Alpha Gamma
Alpha Gamma (ΑΓ) was an American collegiate fraternity.

 It was founded at Cumberland University in Lebanon, Tennessee in 1867.

 About 21 chapters developed, with prominent chapters at Washington & Jefferson College, Trinity University, Mercersburg College, Southwestern Presbyterian
University, Cumberland University, and the West Virginia University.

 The fraternity's badge consisted of a golden shield with a globe, six stars, and a pennant with "ΑΓ."
</item 13>

<item 14>
Falmouth University
Falmouth University (Cornish: Pennskol Aberfala ) is a specialist University for the creative industries based in Falmouth and Penryn, Cornwall, England.

 Founded in 1902, it had previously been the Falmouth School of Art, Falmouth College of Art and Design and then Falmouth College of Arts until it received
taught degree-awarding powers, and the right to use the title "University College", in March 2005.

 In April 2008, University College Falmouth merged with Dartington College of Arts, adding a range of Performance courses to its portfolio.

 On 27 November 2012, a communication was released to the staff and students and local press that 'University College Falmouth is to be granted full university
status in a move that will further its ambition to become one of the top five arts universities in the world.'

 On 9 December 2012, the University College was officially granted full university status by the Privy Council.

 Falmouth University was judged by The Sunday Times to be the UK’s top arts university from 2015-2017.
</item 14>

<item 15>
Syracuse Triad
The Syracuse Triad is the name given to the three women's sororities founded at Syracuse University.

 Alpha Phi was founded first in 1872 by 10 of the original 20 women admitted into Syracuse University.

 Gamma Phi Beta came along two years later in 1874 and with it came the term "sorority," which was coined at the time of its founding.

 (Prior to that, women's Greek-letter organizations used the term "women's fraternity," since no more appropriate term existed.)

 Alpha Gamma Delta completed the triad in 1904.
</item 15>

<item 16>
Blitz Kids
The Blitz Kids were a group of young people who frequented the weekly Blitz club-night in Covent Garden, London in 1979-80, and are credited with launching the
New Romantic subcultural movement.

 It was Andrew Czezowski (Ex manager of The Damned) and Susan Carrington who went on to start The Roxy club with Barry Jones that introduced Steve Strange and
Rusty Egan to the Blitz in Covent Garden, which started the New Romantic Movement.

 Among the many attendees were Rusty Egan, Steve Strange, Boy George, Marilyn, Alice Temple, Perri Lister, Princess Julia, Philip Sallon, Carl Teper and Martin
Degville (later to be the frontman of Tony James' Sigue Sigue Sputnik).

 Crucially, the club lay between two art colleges (St Martin's School and Central School) and became a testbed for student fashion designers who set London
ablaze during the 1980s.
</item 16>

<item 17>
Lyman: first U.S. boys’ reform school (Massachusetts, c.1886–1971), now historic. Massachusetts International Academy: Chinese-student U.S.-college prep
boarding school. Polytech’Paris-UPMC: French research-linked engineering school in an 11-school network. Cal Poly Pomona: public polytechnic; library holds
670,580 books; engineering enrolls 5,600+; environmental design 1,600+; women’s basketball compet
</item 17>

<item 18>
We Are Poets
We Are Poets is a documentary film directed by Daniel Lucchesi and Alex Ramseyer-Bache.

 It follows six young poets from Leeds Young Authors performance poetry group in Leeds on their visit to the international Poetry Slam Competition in Washington
D.C, United States.

 It premièred at Europe's largest Documentary Film festival - Doc/Fest in Sheffield's Showroom Cinema on 11 June 2011, where it won the coveted Sheffield Youth
Jury Award.
</item 18>

<item 19>
The text profiles diverse educational and related institutions worldwide. Highlights include Berat University (Albania), founded in 2009 and expanding to four
faculties; Rotman (Toronto), established in 1950; Auburn, Arizona, Debrecen, Copenhagen, Dalhousie and other research universities; specialist schools such as
Falmouth and Aalborghus; and private or state colleges across Ghana, Malaysia, Norway, Pakistan and elsewhere. It also covers Syracuse sororities, a
</item 19>

<item 20>
Eagle Street College
The Eagle Street College was an informal literary society established in 1885 at the home of James William Wallace in Eagle Street, Bolton, to read and discuss
literary works, particularly the poetry of Walt Whitman, (1819–91).

 The group subsequently became known as the Bolton Whitman Fellowship or Whitmanites.

 Its founder members were Wallace, Dr John Johnston and Fred Wild.

 The group held an annual 'Whitman Day' celebration around the 31 May which was the poet's birthday.
</item 20>
=== END ITEM id=f5d20993ef18644a ===

=== ITEM id=527913a2f6c85041 ===
Gold sentences and facts:
Sentence 0: The College Football Playoff selection committee chose the semifinalists following the conclusion of the 2017 regular season . Alabama and Georgia advanced to the national championship after winning the semifinal games hosted by the Sugar Bowl and the Rose Bowl , respectively , on January 1 , 2018 . The championship game was played at Mercedes - Benz Stadium in Atlanta , Georgia on January 8 , 2018 .
  Fact 0.0: The College Football Playoff selection committee chose the semifinalists.
  Fact 0.1: The semifinalists were chosen following the conclusion of the 2017 regular season.
  Fact 0.2: Alabama advanced to the national championship.
  Fact 0.3: Georgia advanced to the national championship.
  Fact 0.4: Alabama won its semifinal game hosted by the Sugar Bowl on January 1, 2018.
  Fact 0.5: Georgia won its semifinal game hosted by the Rose Bowl on January 1, 2018.
  Fact 0.6: The championship game was played at Mercedes-Benz Stadium in Atlanta, Georgia.
  Fact 0.7: The championship game was played on January 8, 2018.
Sentence 1: The Mercedes - Benz Stadium in Atlanta , Georgia was announced as the host site for the fourth College Football National Championship on November 4 , 2015 .
  Fact 1.0: Mercedes-Benz Stadium in Atlanta, Georgia was announced as the host site for the fourth College Football National Championship.
  Fact 1.1: The host site announcement was made on November 4, 2015.

Retrieved items:
<item 1>
2018 College Football Playoff National Championship
2018 College football Playoff ( edit ) Semifinals Championship January 1 -- Sugar Bowl Mercedes - Benz Superdome , New Orleans 1 Clemson 6 4 Alabama 24 January
8 -- National Championship Mercedes - Benz Stadium , Atlanta 4 Alabama ( OT ) 26 January 1 -- Rose Bowl Rose Bowl , Pasadena 3 Georgia 23 2 Oklahoma 48 3
Georgia ( 2OT ) 54 This bracket : view talk edit The College Football Playoff ( CFP ) selected four teams to advance to the playoff : the Clemson Tigers ,
Oklahoma Sooners , Georgia Bulldogs , and Alabama Crimson Tide . Teams ( edit ) Alabama ( edit ) See also : 2017 Alabama Crimson Tide football team The Alabama
Crimson Tide defeated the Clemson Tigers in the 2018 Sugar Bowl by a score of 24 -- 6 to reach the championship game . The Tide had a 12 -- 1 season , becoming
the SEC West Division co-champions with the Auburn Tigers . The Crimson Tide were coached by Nick Saban .
</item 1>

<item 2>
2018 College Football Playoff National Championship
2018 College football Playoff national championship - wikipedia 2018 College football Playoff national championship Jump to : navigation , search 2018 College
Football Playoff National Championship Alabama Crimson Tide Georgia Bulldogs ( 12 -- 1 ) ( 13 -- 1 ) SEC SEC 26 23 Head coach : Nick Saban Head coach : Kirby
Smart AP Coaches CFP AP Coaches CFP OT Total Alabama 0 0 10 10 6 26 Georgia 0 13 7 0 23 Date January 8 , 2018 Season 2017 Stadium Mercedes - Benz Stadium
Location Atlanta , Georgia MVP Offensive : # 13 QB Tua Tagovailoa , Fr . Alabama Defensive : # 94 DT Da'Ron Payne , Jr .
</item 2>

<item 3>
On January 8, 2018, Alabama defeated Georgia 26–23 in overtime at Mercedes-Benz Stadium in Atlanta to win the College Football Playoff National Championship for
the 2017 season. Alabama, coached by Nick Saban, rallied from a 13–0 halftime deficit; Georgia was led by Kirby Smart. Alabama reached the final by beating
Clemson, while Georgia advanced after a double-overtime Rose Bowl victory over Oklahoma. Freshman quarterback Tua Tagovailoa was named offensive MVP,
</item 3>

<item 4>
2018 College Football Playoff National Championship
On January 8 , 2018 , the network announced that its broadcast would feature a live performance by Kendrick Lamar during halftime . This performance was
separate from the event proper at Mercedes - Benz Stadium ( which featured a traditional halftime show with the marching bands of the participating teams ) ,
and originated from Centennial Olympic Park . Dispute ( edit ) Following an undefeated season in the American Athletic Conference and their victory over the
Auburn Tigers -- who had beaten both the Alabama Crimson Tide and the Georgia Bulldogs in the regular season before losing to Georgia in the 2017 SEC
Championship Game -- in the 2018 Peach Bowl , the UCF Knights claimed to have won the national championship by virtue of being the only undefeated team in the
FBS level of college football . This claim , however , is not recognized by any major poll . The selection committee ranked UCF 12th at the end of the regular
season , below a number of two - loss teams from the Power Five conferences , which left them out of the CFP . UCF announced plans for a victory parade at
Disney World and to hang a national championship banner at their stadium to celebrate this achievement .
</item 4>

<item 5>
2018 College Football Playoff National Championship
1990 Sugar Bowl 1991 Fiesta Bowl 1991 Blockbuster Bowl 1993 Sugar Bowl # 1993 Gator Bowl 1995 Florida Citrus Bowl 1997 Outback Bowl 1998 Music City Bowl 2000
Orange Bowl 2001 Independence Bowl 2004 Music City Bowl 2006 Cotton Bowl Classic 2006 Independence Bowl 2007 Independence Bowl 2009 Sugar Bowl 2010 BCS National
Championship Game # 2011 Capital One Bowl 2012 BCS National Championship Game # 2013 BCS National Championship Game # 2014 Sugar Bowl 2015 Sugar Bowl / 2015
Cotton Bowl Classic ( Dec ) / 2016 College Football Playoff National Championship # 2016 Peach Bowl / 2017 College Football Playoff National Championship # 2018
Sugar Bowl / 2018 College Football Playoff National Championship # # denotes national championship game / denotes College Football Playoff semifinal game
Georgia Bulldogs bowl games 1942 Orange Bowl 1943 Rose Bowl 1946 Oil Bowl 1947 Sugar Bowl 1948 Gator Bowl 1949 Orange Bowl 1950 Presidential Cup 1960 Orange
Bowl 1964 Sun Bowl 1966 Cotton Bowl Classic
</item 5>

<item 6>
2018 College Football Playoff National Championship
Alabama Defensive : # 94 DT Da'Ron Payne , Jr . Alabama Favorite Alabama by 3.5 National anthem Zac Brown Band Referee Dan Capron ( Big Ten ) Halftime show
Georgia Redcoat Marching Band Million Dollar Band Attendance 77,430 United States TV coverage Network ESPN / ESPN Radio / ESPN Deportes Announcers Chris Fowler
, Kirk Herbstreit , Maria Taylor and Tom Rinaldi ( ESPN ) Sean McDonough , Todd Blackledge , Holly Rowe and Ian Fitzsimmons ( ESPN Radio ) College Football
Playoff National Championship < 2017 2019 > The 2018 College Football Playoff National Championship was a college football bowl game that determined the
national champion in the NCAA Division I Football Bowl Subdivision for the 2017 season . The Alabama Crimson Tide defeated the Georgia Bulldogs 26 -- 23 in
overtime . Alabama overcame a 13 -- 0 deficit at halftime . Tua Tagovailoa and Da'Ron Payne were respectively named the offensive and defensive players of the
game . The College Football Playoff selection committee chose the semifinalists following the conclusion of the 2017 regular season .
</item 6>

<item 7>
The 2017–18 college football bowl season included games from December through January. The College Football Playoff semifinals were the Rose and Sugar Bowls on
January 1, followed by the National Championship Game on January 8, 2018. All-star games included the East–West Shrine Game and NFLPA Collegiate Bowl (January
20) and Senior Bowl (January 27). The material also links to FBS championship seasons from 2007 through 2019.
</item 7>

<item 8>
Alabama beat Georgia 26–23 in overtime for the 2018 College Football Playoff National Championship. Georgia led 13–0 and 20–7 before Alabama tied the game at
20. After a Georgia field goal in overtime, Tua Tagovailoa threw a 41-yard touchdown to DeVonta Smith for the win. Tagovailoa passed for three touchdowns; Jake
Fromm threw for 232 yards. ESPN televised the game.
</item 8>

<item 9>
2018 College Football Playoff National Championship
1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018
Division III 1973 1976 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007
2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Games played in January are denoted by an asterisk Alabama Crimson Tide bowl games 1926 Rose Bowl 1927 Rose
Bowl 1931 Rose Bowl
</item 9>

<item 10>
The text is a fragmented index of college football championship games and seasons, listing years for the FBS/I-A, FCS/I-AA, Division II, and Division III
championships. It highlights the 2018 College Football Playoff National Championship, notes that an asterisk marks games played in January, and begins a list of
Alabama’s bowl games with Rose Bowl appearances in 1926, 1927, and 1931.
</item 10>

<item 11>
2018 College Football Playoff National Championship
28 ) Camping World ( Dec. 28 ) Alamo ( Dec. 28 ) Holiday ( Dec. 28 ) Belk ( Dec. 29 ) Cotton ( Dec. 29 ) Sun ( Dec. 29 ) Music City ( Dec. 29 ) Arizona ( Dec.
29 ) Fiesta ( Dec. 30 ) Liberty ( Dec. 30 ) Orange ( Dec. 30 ) TaxSlayer ( Dec. 30 ) Citrus ( Jan. 1 ) Outback ( Jan. 1 ) Peach ( Jan. 1 ) College Football
Playoff games : Rose ( semifinal ) ( Jan. 1 ) Sugar ( semifinal ) ( Jan. 1 ) National Championship Game ( Jan. 8 ) All - Star Games East -- West Shrine Game (
Jan. 20 ) NFLPA Collegiate Bowl ( Jan. 20 ) Senior Bowl ( Jan. 27 ) NCAA Football Championship Games Division I FBS 2007 * 2008 * 2009 * 2010 * 2011 * 2012 *
2013 * 2014 * 2015 * 2016 * 2017 * 2018 * 2019 *
</item 11>

<item 12>
2018 College Football Playoff National Championship
champions Mythical national championship Plus - One system Power Five conferences Championship games for each season are played in January , while semifinal
games are identified by season year , alternating between December and January Links to related articles 2017 -- 18 NCAA football bowl game season New Mexico (
Dec. 16 ) Las Vegas ( Dec. 16 ) Camellia ( Dec. 16 ) Cure ( Dec. 16 ) New Orleans ( Dec. 16 ) Boca Raton ( Dec. 19 ) Frisco ( Dec. 20 ) Gasparilla ( Dec. 21 )
Famous Idaho Potato ( Dec. 22 ) Bahamas ( Dec. 22 ) Armed Forces ( Dec. 23 ) Birmingham ( Dec. 23 ) Dollar General ( Dec. 23 ) Hawaii ( Dec. 24 ) Quick Lane (
Dec. 26 ) Heart of Dallas ( Dec. 26 ) Cactus ( Dec. 26 ) Independence ( Dec. 27 ) Pinstripe ( Dec. 27 ) Texas ( Dec. 27 ) Foster Farms ( Dec. 27 ) Military (
Dec. 28 ) Camping World ( Dec. 28 ) Alamo ( Dec.
</item 12>

<item 13>
2018 College Football Playoff National Championship
Jump up ^ Gartland , Dan ( January 3 , 2018 ) . `` UCF Is Hanging a National Championship Banner at Its Stadium '' . Sports Illustrated . Retrieved January 10 ,
2018 . Jump up ^ Chavez , Chris ( January 3 , 2018 ) . `` UCF AD Says Coaches Will Be Paid National Championship Bonuses '' . SI.com . Retrieved January 11 ,
2018 . Jump up ^ September 1 , 2018 ( January 9 , 2018 ) . `` Alabama is No. 1 in final AP poll for 11th time ; UCF 6th '' . Msn.com . Retrieved January 16 ,
2018 . Jump up ^ Kercheval , Ben ( January 9 , 2018 ) . `` Coaches Poll Top 25 : Alabama unanimous No. 1 , UCF finishes outside top five '' . CBSSports.com .
Retrieved January 16 , 2018 . External links ( edit ) Media related to 2018 College Football Playoff National Championship at Wikimedia Commons College Football
Playoff Championships Overview College Football
</item 13>

<item 14>
The January 8, 2018, CFP National Championship featured Georgia versus Alabama; Kendrick Lamar performed a separate halftime show at Centennial Olympic Park,
while the stadium hosted the teams’ marching bands. Undefeated UCF claimed a national title after beating Auburn in the Peach Bowl, but the CFP committee had
ranked it 12th and excluded it from the playoff. Major polls did not recognize the claim. UCF planned a Disney World parade and a championship banner.
</item 14>

<item 15>
2018 College Football Playoff National Championship
Jump up ^ Alex Scarbrough ( November 4 , 2015 ) . `` Atlanta , Santa Clara and New Orleans land CFP title games for 2018 -- 20 '' . ESPN.com . Retrieved
November 4 , 2015 . ^ Jump up to : `` Selection Committee Rankings : Final Top 25 Rankings '' ( PDF ) . College Football Playoff . December 3 , 2017 . Retrieved
December 3 , 2017 . Jump up ^ `` Alabama 's Sugar Bowl win against Clemson sets up all - SEC final : Final score , stats , analysis '' . nola.com . January 1 ,
2018 . Retrieved January 2 , 2018 . Jump up ^ Emerson , Seth ( January 1 , 2018 ) . `` Georgia to play for national championship after Rose Bowl win in 2 OT ''
. ajc.com . Retrieved January 2 , 2018 . ^ Jump up to : Hoffman , Benjamin ; Drape , Joe ; Tracy , Marc ( January 8 , 2018 ) . `` National Championship Game :
Georgia vs.
</item 15>

<item 16>
2018 College Football Playoff National Championship
Alabama and Georgia advanced to the national championship after winning the semifinal games hosted by the Sugar Bowl and the Rose Bowl , respectively , on
January 1 , 2018 . The championship game was played at Mercedes - Benz Stadium in Atlanta , Georgia on January 8 , 2018 . Contents ( hide ) 1 Background 2 2018
College Football Playoff 3 Teams 3.1 Alabama 3.2 Georgia 4 Game summary 4.1 Scoring summary 4.2 Statistics 5 Broadcasting 6 Dispute 7 See also 8 References 9
External links Background ( edit ) The Mercedes - Benz Stadium in Atlanta , Georgia was announced as the host site for the fourth College Football National
Championship on November 4 , 2015 .
</item 16>

<item 17>
2018 College Football Playoff National Championship
related to 2018 College Football Playoff National Championship at Wikimedia Commons College Football Playoff Championships Overview College Football Playoff
National Championship Games 2014 -- 15 2015 -- 16 2016 -- 17 2017 -- 18 2018 -- 19 2019 -- 20 2020 -- 21 Semifinal Bowls Rose 2014 ( Jan 2015 ) 2017 ( Jan 2018
) 2020 ( Jan 2021 ) Sugar 2014 ( Jan 2015 ) 2017 ( Jan 2018 ) 2020 ( Jan 2021 ) Orange 2015 ( Dec 2015 ) 2018 ( Dec 2018 ) Cotton 2015 ( Dec 2015 ) 2018 ( Dec
2018 ) Peach 2016 ( Dec 2016 ) 2019 ( Dec 2019 ) Fiesta 2016 ( Dec 2016 ) 2019 ( Dec 2019 ) Other List of College Football Playoff games New Year 's Six College
Football Playoff National Championship Trophy NCAA Division I FBS champions Mythical national championship Plus - One system Power Five conferences Championship
games for each season are played in
</item 17>

<item 18>
2018 College Football Playoff National Championship
`` National Championship Game : Georgia vs. Alabama Live Score '' . The New York Times . Retrieved January 8 , 2018 . Jump up ^ Perez , A.J. ( January 9 , 2018
) . `` CFP players of the game : Alabama 's Tua Tagovailoa and Da'Ron Payne '' . USA Today . Retrieved January 9 , 2018 . Jump up ^ `` Kendrick Lamar to Perform
at College Football Playoff Title Game '' . Billboard . Retrieved December 20 , 2017 . Jump up ^ Baker , Matt ( January 3 , 2018 ) . `` UCF is really claiming a
national championship '' . tampabay.com . Retrieved January 7 , 2018 . Jump up ^ Rollins , Khadrice ( January 2 , 2018 ) . `` UCF Is Having a Parade at Disney
World for National Championship Caliber Season '' . Sports Illustrated . Retrieved January 10 , 2018 . Jump up ^ Gartland , Dan ( January 3 , 2018 ) .
</item 18>

<item 19>
The page concerns the 2018 College Football Playoff National Championship and lists CFP title-game seasons from 2014–15 through 2020–21. It also outlines
semifinal bowl rotations—Rose, Sugar, Orange, Cotton, Peach, and Fiesta—and links to related topics, including playoff games, the New Year’s Six, the
championship trophy, and national champions.
</item 19>

<item 20>
The excerpt lists bowl appearances, including the 2018 Rose Bowl and College Football Playoff National Championship; “#” marks a national championship game and
“/” a playoff semifinal. It also lists 2017–18 NCAA Division I championship sports, from baseball, basketball, and football (FBS/FCS) to volleyball, water polo,
and wrestling. Football (FBS) is noted as not an officially sanctioned NCAA championship.
</item 20>
=== END ITEM id=527913a2f6c85041 ===
