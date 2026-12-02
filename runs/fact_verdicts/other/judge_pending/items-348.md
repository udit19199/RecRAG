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

=== ITEM id=545dd2a20772f4e9 ===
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
Lithium and its compounds have several industrial applications , including heat - resistant glass and ceramics , lithium grease lubricants , flux additives for
iron , steel and aluminium production , lithium batteries , and lithium - ion batteries . These uses consume more than three quarters of lithium production .
Lithium is present in biological systems in trace amounts ; its functions are uncertain . Lithium salts have proven to be useful as a mood - stabilizing drug in
the treatment of bipolar disorder in humans . Contents ( hide ) 1 Properties 1.1 Atomic and physical 1.2 Chemistry and compounds 1.3 Isotopes 2 Occurrence 2.1
Astronomical 2.2 Terrestrial 2.3 Biological 3 History 4 Production 4.1 Reserves 4.2 Pricing 4.3 Extraction 5 Uses 5.1 Ceramics and glass 5.2 Electrical and
electronics 5.3 Lubricating greases 5.4 Metallurgy 5.5 Silicon nano - welding 5.6 Other chemical and industrial uses 5.6. 1 Pyrotechnics 5.6. 2 Air purification
5.6.
</item 1>

<item 2>
Lithium
Lithium - wikipedia Lithium Jump to : navigation , search This article is about the chemical element . For the use of lithium as a medication , see Lithium (
medication ) . For other uses , see Lithium ( disambiguation ) . It has been suggested that Lithium as an investment be merged into this article . ( Discuss )
Proposed since June 2017 . Lithium , Li Lithium floating in oil General properties Pronunciation / ˈlɪθiəm / ​ ( LI - thee - əm ) Appearance silvery - white
Standard atomic weight ( A ) ( 7000693800000000000 ♠ 6.938 , 7000699700000000000 ♠ 6.997 ) conventional : 7000694000000000000 ♠ 6.94 Lithium in the periodic
table Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium Silicon Phosphorus Sulfur Chlorine Argon Potassium
Calcium Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton Rubidium
</item 2>

<item 3>
Lithium
Another significant mineral of lithium is lepidolite . A newer source for lithium is hectorite clay , the only active development of which is through the
Western Lithium Corporation in the United States . At 20 mg lithium per kg of Earth 's crust , lithium is the 25th most abundant element . According to the
Handbook of Lithium and Natural Calcium , `` Lithium is a comparatively rare element , although it is found in many rocks and some brines , but always in very
low concentrations . There are a fairly large number of both lithium mineral and brine deposits but only comparatively few of them are of actual or potential
commercial value . Many are very small , others are too low in grade . '' The US Geological Survey estimates that in 2010 , Chile had the largest reserves by
far ( 7.5 million tonnes ) and the highest annual production ( 8,800 tonnes ) . One of the largest reserve bases of lithium is in the Salar de Uyuni area of
Bolivia , which has 5.4 million tonnes . Other major suppliers include Australia , Argentina and China .
</item 3>

<item 4>
Lithium
000,000 Portugal 200 60,000 N / A Russia - - 1,000,000 Serbia - - 1,000,000 United States 38,000 6,900,000 Zimbabwe 900 23,000 100,000 + World total 32,500
14,000,000 46,900,000 See also : Lithium minerals Although lithium is widely distributed on Earth , it does not naturally occur in elemental form due to its
high reactivity . The total lithium content of seawater is very large and is estimated as 230 billion tonnes , where the element exists at a relatively constant
concentration of 0.14 to 0.25 parts per million ( ppm ) , or 25 micromolar ; higher concentrations approaching 7 ppm are found near hydrothermal vents .
Estimates for the Earth 's crustal content range from 20 to 70 ppm by weight . In keeping with its name , lithium forms a minor part of igneous rocks , with the
largest concentrations in granites . Granitic pegmatites also provide the greatest abundance of lithium - containing minerals , with spodumene and petalite
being the most commercially viable sources .
</item 4>

<item 5>
Lithium
Internal shorts from manufacturing defect or physical damage can lead to spontaneous thermal runaway . See also ( edit ) Dilithium List of countries by lithium
production Lithium as an investment Lithium compounds Lithium ( medication ) Lithium soap Lithium - ion battery Lithium -- air battery Books View or order
collections of articles Lithium Period 2 elements Alkali metals Chemical elements ( sorted alphabetically ) Chemical elements ( sorted by number ) Portals
Access related topics Chemistry portal Find out more on Wikipedia 's Sister projects Media from Commons Definitions from Wiktionary Textbooks from Wikibooks
Learning resources from Wikiversity Notes ( edit ) ^ Jump up to : Apendixes Archived 6 November 2011 at the Wayback Machine ... By USGS definitions , the
reserve base `` may encompass those parts of the resources that have a reasonable potential for becoming economically available within planning horizons beyond
those that assume proven technology and current economics . The reserve base includes those resources that are currently economic ( reserves ) , marginally
economic ( marginal reserves ) , and some of those that are currently subeconomic ( subeconomic resources ) . ''
</item 5>

<item 6>
Lithium
When cut open , it exhibits a metallic luster , but moist air corrodes it quickly to a dull silvery gray , then black tarnish . It never occurs freely in nature
, but only in ( usually ionic ) compounds , such as pegmatitic minerals which were once the main source of lithium . Due to its solubility as an ion , it is
present in ocean water and is commonly obtained from brines . Lithium metal is isolated electrolytically from a mixture of lithium chloride and potassium
chloride . The nucleus of the lithium atom verges on instability , since the two stable lithium isotopes found in nature have among the lowest binding energies
per nucleon of all stable nuclides . Because of its relative nuclear instability , lithium is less common in the solar system than 25 of the first 32 chemical
elements even though its nuclei are very light : it is an exception to the trend that heavier nuclei are less common . For related reasons , lithium has
important uses in nuclear physics . The transmutation of lithium atoms to helium in 1932 was the first fully man - made nuclear reaction , and lithium deuteride
serves as a fusion fuel in staged thermonuclear weapons .
</item 6>

<item 7>
Lithium
We are not aware of any discoveries of lithium , ' he said . '' Lithia ( `` lithium brine '' ) is associated with tin mining areas in Cornwall , England and an
evaluation project from 400 - metre deep test boreholes is under consideration . If successful the hot brines will also provide geothermal energy to power the
lithium extraction and refining process . Biological ( edit ) Lithium is found in trace amount in numerous plants , plankton , and invertebrates , at
concentrations of 69 to 5,760 parts per billion ( ppb ) . In vertebrates the concentration is slightly lower , and nearly all vertebrate tissue and body fluids
contain lithium ranging from 21 to 763 ppb . Marine organisms tend to bioaccumulate lithium more than terrestrial organisms . Whether lithium has a
physiological role in any of these organisms is unknown . History ( edit ) Johan August Arfwedson is credited with the discovery of lithium in 1817 Petalite (
LiAlSi O ) was discovered in 1800 by the Brazilian chemist and statesman José Bonifácio de Andrada e Silva in a mine on the island of Utö , Sweden .
</item 7>

<item 8>
Lithium
Bibcode : 2011JPS ... 196.1593 W . doi : 10.1016 / j. jpowsour. 2010.08. 056 . Jump up ^ Gaines , LL . Nelson , P. ( 2010 ) . `` Lithium - Ion Batteries :
Examining Material Demand and Recycling Issues '' . Argonne National Laboratory . Archived from the original on 3 August 2016 . Retrieved 11 June 2016 . CS1
maint : Multiple names : authors list ( link ) Jump up ^ `` University of Michigan and Ford researchers see plentiful lithium resources for electric vehicles ''
. Green Car Congress . 3 August 2011 . Archived from the original on 16 September 2011 . Retrieved 11 August 2011 . Jump up ^ `` The Precious Mobile Metal '' .
The Financialist . Credit Suisse . 9 June 2014 . Archived from the original on 23 February 2016 . Retrieved 19 June 2014 .
</item 8>

<item 9>
Lithium
Each batch takes from 18 to 24 months . In 1998 , the price of lithium was about 95 USD / kg ( or 43 USD / lb ) . Reserves ( edit ) Worldwide identified
reserves in 2008 were estimated by the US Geological Survey ( USGS ) to be 13 million tonnes , though an accurate estimate of world lithium reserves is
difficult . One reason for this is that most lithium classification schemes are developed for solid ore deposits , whereas brine is a fluid that is problematic
to treat with the same classification scheme due to varying concentrations and pumping effects . The world has been estimated to contain about 15 million tonnes
of lithium reserves , while 65 million tonnes of known resources are reasonable . A total of 75 % of everything can typically be found in the ten largest
deposits of the world . Another study noted that 83 % of the geological resources of lithium are located in six brine , two pegmatite , and two sedimentary
deposits . Deposits are found in South America throughout the Andes mountain chain . Chile is the leading producer , followed by Argentina . Both countries
recover lithium from brine pools .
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
Lithium hydroxide is a strong base and , when heated with a fat , produces a soap made of lithium stearate . Lithium soap has the ability to thicken oils , and
it is used to manufacture all - purpose , high - temperature lubricating greases . Metallurgy ( edit ) Lithium ( e.g. as lithium carbonate ) is used as an
additive to continuous casting mould flux slags where it increases fluidity , a use which accounts for 5 % of global lithium use ( 2011 ) . Lithium compounds
are also used as additives ( fluxes ) to foundry sand for iron casting to reduce veining . Lithium ( as lithium fluoride ) is used as an additive to aluminium
smelters ( Hall -- Héroult process ) , reducing melting temperature and increasing electrical resistance , a use which accounts for 3 % of production ( 2011 ) .
When used as a flux for welding or soldering , metallic lithium promotes the fusing of metals during the process and eliminates the forming of oxides by
absorbing impurities .
</item 11>

<item 12>
Lithium
The development of lithium ion batteries increased the demand for lithium and became the dominant use in 2007 . With the surge of lithium demand in batteries in
the 2000s , new companies have expanded brine extraction efforts to meet the rising demand . Production ( edit ) Satellite images of the Salar del Hombre Muerto
, Argentina ( left ) , and Uyuni , Bolivia ( right ) , salt flats that are rich in lithium . The lithium - rich brine is concentrated by pumping it into solar
evaporation ponds ( visible in the left image ) . World production trend of lithium Lithium production has greatly increased since the end of World War II . The
metal is separated from other elements in igneous minerals . The metal is produced through electrolysis from a mixture of fused 55 % lithium chloride and 45 %
potassium chloride at about 450 ° C . As of 2015 , most of the world 's lithium production is in South America , where lithium - containing brine is extracted
from underground pools and concentrated by solar evaporation . The standard extraction technique is to evaporate water from brine . Each batch takes from 18 to
24 months .
</item 12>

<item 13>
Lithium
Worldwide , this is one of the largest use for lithium compounds . Glazes containing lithium oxides are used for ovenware . Lithium carbonate ( Li CO ) is
generally used in this application because it converts to the oxide upon heating . Electrical and electronics ( edit ) Late in the 20th century , lithium became
an important component of battery electrolytes and electrodes , because of its high electrode potential . Because of its low atomic mass , it has a high charge
- and power - to - weight ratio . A typical lithium - ion battery can generate approximately 3 volts per cell , compared with 2.1 volts for lead - acid or 1.5
volts for zinc - carbon cells . Lithium - ion batteries , which are rechargeable and have a high energy density , should not be confused with lithium batteries
, which are disposable ( primary ) batteries with lithium or its compounds as the anode . Other rechargeable batteries that use lithium include the lithium -
ion polymer battery , lithium iron phosphate battery , and the nanowire battery . Lubricating greases ( edit ) Main article : Lithium grease The third most
common use of lithium is in greases .
</item 13>

<item 14>
Lithium
technologyreview.com Jump up ^ Wald , M. ( 2011 - 09 - 28 ) Start - Up in California Plans to Capture Lithium , and Market Share Archived 8 April 2017 at the
Wayback Machine ... The New York Times ^ Jump up to : `` Lithium '' ( PDF ) . 2016 . Archived ( PDF ) from the original on 30 November 2016 . Retrieved 29
November 2016 -- via US Geological Survey ( USGS ) . Jump up ^ Worldwide demand by sector Archived 7 September 2014 at the Wayback Machine . Jump up ^ Clark ,
Jim ( 2005 ) . `` Some Compounds of the Group 1 Elements '' . chemguide.co.uk . Archived from the original on 27 June 2013 . Retrieved 8 August 2013 . Jump up ^
`` Disposable Batteries - Choosing between Alkaline and Lithium Disposable Batteries '' . Batteryreview.org . Archived from the original on 6 January 2014 .
Retrieved 10 October 2013 .
</item 14>

<item 15>
Lithium
Extraction ( edit ) Lithium salts are extracted from water in mineral springs , brine pools , and brine deposits . Lithium is present in seawater , but
commercially viable methods of extraction have yet to be developed . Another potential source of lithium is the leachates of geothermal wells , which are
carried to the surface . Recovery of lithium has been demonstrated in the field ; the lithium is separated by simple filtration . The process and environmental
costs are primarily those of the already - operating well ; net environmental impacts may thus be positive . Uses ( edit ) Estimates of global lithium uses in
2015 Ceramics and glass ( 32 % ) Batteries ( 35 % ) Lubricating greases ( 9 % ) Continuous casting ( 5 % ) Air treatment ( 5 % ) Polymers ( 4 % ) Primary
aluminum production ( 1 % ) Pharmaceuticals ( < 1 % ) Other ( 9 % ) Ceramics and glass ( edit ) Lithium oxide is widely used as a flux for processing silica ,
reducing the melting point and viscosity of the material and leading to glazes with improved physical properties including low coefficients of thermal expansion
.
</item 15>

<item 16>
Lithium
The stockpiled lithium was depleted in lithium - 6 by 75 % , which was enough to affect the measured atomic weight of lithium in many standardized chemicals ,
and even the atomic weight of lithium in some `` natural sources '' of lithium ion which had been `` contaminated '' by lithium salts discharged from isotope
separation facilities , which had found its way into ground water . Lithium was used to decrease the melting temperature of glass and to improve the melting
behavior of aluminium oxide when using the Hall - Héroult process . These two uses dominated the market until the middle of the 1990s . After the end of the
nuclear arms race , the demand for lithium decreased and the sale of Department of Energy stockpiles on the open market further reduced prices . In the mid
1990s , several companies started to extract lithium from brine which proved to be a less expensive than underground or open - pit mining . Most of the mines
closed or shifted their focus to other materials because only the ore from zoned pegmatites could be mined for a competitive price . For example , the US mines
near Kings Mountain , North Carolina closed before the beginning of the 21st century .
</item 16>

<item 17>
Lithium
Li can also be generated in carbon stars . Lithium isotopes fractionate substantially during a wide variety of natural processes , including mineral formation (
chemical precipitation ) , metabolism , and ion exchange . Lithium ions substitute for magnesium and iron in octahedral sites in clay minerals , where Li is
preferred to Li , resulting in enrichment of the light isotope in processes of hyperfiltration and rock alteration . The exotic Li is known to exhibit a nuclear
halo . The process known as laser isotope separation can be used to separate lithium isotopes , in particular Li from Li . Nuclear weapons manufacture and other
nuclear physics applications are a major source of artificial lithium fractionation , with the light isotope Li being retained by industry and military
stockpiles to such an extent that it has caused slight but measurable change in the Li to Li ratios in natural sources , such as rivers . This has led to
unusual uncertainty in the standardized atomic weight of lithium , since this quantity depends on the natural abundance ratios of these naturally - occurring
stable lithium isotopes , as they are available in commercial lithium mineral sources .
</item 17>

<item 18>
Lithium
LiClO LiClO LiCoO LiF LiH LiI LiIO Li IrO Li MoO LiNH Li NH LiN Li N LiNO LiNO LiNbO LiOH LiO Li O Li O LiPF Li PtO Li Po Li RuO Li S Li SO Li SO Li SiO LiTaO
Li TiO Organic 12 - hydroxystearate acetate aspartate citrate diisopropylamide orotate succinate stearate organolithiums Minerals Amblygonite Elbaite Eucryptite
Jadarite Lepidolite Lithiophilite Petalite Pezzottaite Saliotite Spodumene Sugilite Tourmaline Zabuyelite Zinnwaldite LCCN : sh85077577 GND : 4036037 - 4 BNF :
cb119338639 ( data ) NDL : 00569575 BNE : XX531331 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Lithium&oldid=819518707 '' Categories : Lithium
Alkali metals Chemical elements Reducing agents Hidden categories : Webarchive template wayback links Wikipedia articles needing page
</item 18>

<item 19>
Lithium
2 10 cm / mol ( 298 K ) Young 's modulus 4.9 GPa Shear modulus 4.2 GPa Bulk modulus 11 GPa Mohs hardness 0.6 Brinell hardness 5 MPa CAS Number 7439 - 93 - 2
History Discovery Johan August Arfwedson ( 1817 ) First isolation William Thomas Brande ( 1821 ) Main isotopes of lithium Isotope Abundance Half - life ( t )
Decay mode Product Li 5 % stable Li 95 % stable Li content may be as low as 3.75 % in natural samples . Li would therefore have a content of up to 96.25 % .
view talk references in Wikidata Lithium ( from Greek : λίθος , translit . lithos , lit . ' stone ' ) is a chemical element with symbol Li and atomic number 3 .
It is a soft , silvery - white alkali metal . Under standard conditions , it is the lightest metal and the lightest solid element . Like all alkali metals ,
lithium is highly reactive and flammable , and is stored in mineral oil .
</item 19>

<item 20>
Lithium
However , it was not until 1817 that Johan August Arfwedson , then working in the laboratory of the chemist Jöns Jakob Berzelius , detected the presence of a
new element while analyzing petalite ore . This element formed compounds similar to those of sodium and potassium , though its carbonate and hydroxide were less
soluble in water and more alkaline . Berzelius gave the alkaline material the name `` lithion / lithina '' , from the Greek word λιθoς ( transliterated as
lithos , meaning `` stone '' ) , to reflect its discovery in a solid mineral , as opposed to potassium , which had been discovered in plant ashes , and sodium ,
which was known partly for its high abundance in animal blood . He named the metal inside the material `` lithium '' . Arfwedson later showed that this same
element was present in the minerals spodumene and lepidolite . In 1818 , Christian Gmelin was the first to observe that lithium salts give a bright red color to
flame . However , both Arfwedson and Gmelin tried and failed to isolate the pure element from its salts .
</item 20>
=== END ITEM id=545dd2a20772f4e9 ===

=== ITEM id=41a866f26cdf33a5 ===
Gold sentences and facts:
Sentence 0: August or Auguste Brancart (21 July 1851 - 1894?)
  Fact 0.0: August Brancart is also known as Auguste Brancart.
  Fact 0.1: August Brancart was born on 21 July 1851.
  Fact 0.2: The end date given for August Brancart is 1894, with a question mark.
Sentence 1:  He also published work of the Decadent movement such as "Monsieur Vénus" by Rachilde.
  Fact 1.0: Brancart published work of the Decadent movement.
  Fact 1.1: Brancart published "Monsieur Vénus" by Rachilde.
  Fact 1.2: "Monsieur Vénus" by Rachilde is an example of Decadent movement work.
Sentence 2: The Decadent Movement was a late 19th-century artistic and literary movement, centered in Western Europe, that followed an aesthetic ideology of excess and artificiality.
  Fact 2.0: The Decadent Movement was an artistic and literary movement.
  Fact 2.1: The Decadent Movement was a late 19th-century movement.
  Fact 2.2: The Decadent Movement was centered in Western Europe.
  Fact 2.3: The Decadent Movement followed an aesthetic ideology of excess.
  Fact 2.4: The Decadent Movement followed an aesthetic ideology of artificiality.

Retrieved items:
<item 1>
Guillaume Morissette
Guillaume Morissette (born 1984) is a Canadian fiction writer and poet based in Montreal, Quebec.

 His work has frequently been associated with the Alt Lit movement, with Dazed & Confused magazine describing him as "Canada's Alt Lit poster boy."

 He has published stories, poems and essays online and in print, in venues such as "Maisonneuve", "Little Brother", "Broken Pencil", "Shabby Doll House" and
"Thought Catalog", and was listed as one of CBC Books' "Writers to Watch" for 2014.
</item 1>

<item 2>
Reminiscence of Marie A.
"Reminiscence of Marie A." or "Memory of Marie A." (German: ""Erinnerung an die Marie A."") is a 1920 poem by German poet and playwright Bertold Brecht
(1889-1956) that was first published in his collection "Die Hauspostille" (1927).

 Brecht wrote the poem in his notebook on 21 February 1920 on a train to Berlin.

 The poem is a reminiscence of time spent with a former lover and a kiss beneath a plum tree remembered only because of the memory of a passing white cloud.
</item 2>

<item 3>
Decadent movement
The Decadent Movement was a late 19th-century artistic and literary movement, centered in Western Europe, that followed an aesthetic ideology of excess and
artificiality.

 The visual artist Félicien Rops's body of work and Joris-Karl Huysmans's novel "Against Nature" (1884) are considered the prime examples of the decadent
movement.

 It first flourished in France and then spread throughout Europe and to the United States.

 The movement was characterized by self-disgust, sickness at the world, general skepticism, delight in perversion and employment of crude humor and a belief in
the superiority of human creativity over logic and the natural world.
</item 3>

<item 4>
Jacques Feyder
Jacques Feyder (] ; 21 July 1885 – 24 May 1948) was a Belgian actor, screenwriter and film director who worked principally in France, but also in the USA,
Britain and Germany.

 He was a leading director of silent films during the 1920s, and in the 1930s he became associated with the style of poetic realism in French cinema.

 He adopted French nationality in 1928.
</item 4>

<item 5>
Auguste Brancart
August or Auguste Brancart (21 July 1851 - 1894?)

 was a Belgian publisher of pornographic literature, credited with the first publication of "My Secret Life".

 He published translations of English pornography into French and vice versa for English publishers such as Edward Avery.

 He also published work of the Decadent movement such as "Monsieur Vénus" by Rachilde.
</item 5>

<item 6>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 6>

<item 7>
The entries survey literature, theatre, film, music, and curiosities: French Decadence favored artifice and excess; Camus staged Dostoyevsky’s *The Possessed*
in 1959; Algren won the 1950 National Book Award; Poe satirized Gothic fiction; Moorcock wrote Elric and science-fiction novels; Nin’s diaries and erotica
appeared partly posthumously. Wilde’s *Dorian Gray* faced censorship and condemnation. Verne’s
</item 7>

<item 8>
The Fall (Camus novel)
The Fall (French: La Chute ) is a philosophical novel by Albert Camus.

 First published in 1956, it is his last complete work of fiction.

 Set in Amsterdam, "The Fall" consists of a series of dramatic monologues by the self-proclaimed "judge-penitent" Jean-Baptiste Clamence, as he reflects upon
his life to a stranger.

 In what amounts to a confession, Clamence tells of his success as a wealthy Parisian defense lawyer who was highly respected by his colleagues; his crisis, and
his ultimate "fall" from grace, was meant to invoke, in secular terms, The Fall of Man in the Garden of Eden.

 "The Fall" explores themes of innocence, imprisonment, non-existence, and truth.

 In a eulogy to Albert Camus, existentialist philosopher Jean-Paul Sartre described the novel as "perhaps the most beautiful and the least understood" of Camus'
books.
</item 8>

<item 9>
Albert Camus
Albert Camus (] ; 7 November 1913 – 4 January 1960) was a French philosopher, author, and journalist.

 His views contributed to the rise of the philosophy known as absurdism.

 He wrote in his essay "The Rebel" that his whole life was devoted to opposing the philosophy of nihilism while still delving deeply into individual freedom.

 He won the Nobel Prize in Literature in 1957.
</item 9>

<item 10>
Niccolò Barbieri
Niccolò (or Nicolò) Barbieri (Vercelli, 1586 - 1641) was an Italian writer and actor of the commedia dell'arte theatrical genre.

 He was also known as Beltrame di Milano ("Beltrame of Milan") in reference to one of his most popular characters, Beltrame; this was the main character of one
of Barbieri's best known plays, "L'inavertito", which is known to have inspired Moliere's "L'Étourdi ou Les Contretemps" ("The Blunderer").

 Besides popularizing Beltrame, Barbieri is also credited with creating another "commedia dell'arte" mask, Scapino.
</item 10>

<item 11>
Maurice Browne
Maurice Browne (12 February 1881 – 21 January 1955), born in Reading, England, was best known as a theater producer in the United States and the UK.

 The Cambridge-educated Browne was also a poet, actor, and theater director.

 He has been credited, along with his then-wife Ellen Van Volkenburg, with being the founder of the Little Theatre Movement in America through his work with the
Chicago Little Theatre.

 Browne and Van Volkenburg went on to found the department of drama at the Cornish School in Seattle in 1918, now Cornish College of the Arts.

 Browne's greatest triumph came in 1929 when he produced "Journey's End", by R. C. Sherriff in London.
</item 11>

<item 12>
Hermann Brunn
Karl Hermann Brunn (1 August 1862 – 20 September 1939) was a German mathematician, known for his work in convex geometry (see Brunn–Minkowski inequality) and in
knot theory.

 Brunnian links are named after him, as his 1892 article "Über Verkettung" included examples of such links.
</item 12>

<item 13>
The entries cover pornographic publisher Auguste Brancart; Albert Camus, his absurdist philosophy, Nobel Prize, fiction and essays opposing nihilism and capital
punishment; and his biographers. Other topics include the disputed Smiley Face murder theory; Joe McGinniss, Jeffrey MacDonald and the Fatal Vision controversy;
the Guantánamo memoir Enemy Combatant; New Zealand’s Parker–Hulme case and Mazengarb Report; the Lindbergh kidnapping; Nazi collaborator Christian de
</item 13>

<item 14>
The Exception and the Rule
The Exception and the Rule (in German Die Ausnahme und die Regel) is a short play by German playwright Bertolt Brecht and is one of several "Lehrstücke"
(Teaching plays) he wrote around 1929/30.

 The objective of Brecht's Lehrstücke was that they be taken on tour and performed in schools or in factories to educate the masses about socialist politics.
</item 14>

<item 15>
The Rebel (book)
The Rebel (French: "L'Homme révolté" ) is a 1951 book-length essay by Albert Camus, which treats both the metaphysical and the historical development of
rebellion and revolution in societies, especially Western Europe.

 Camus relates writers and artists as diverse as Epicurus and Lucretius, Marquis de Sade, Georg Wilhelm Friedrich Hegel, Fyodor Dostoyevsky, Friedrich
Nietzsche, Max Stirner, André Breton, and others in an integrated, historical portrait of man in revolt.

 Examining both rebellion and revolt, which may be seen as the same phenomenon in personal and social frames, Camus examines several 'countercultural' figures
and movements from the history of Western thought and art, noting the importance of each in the overall development of revolutionary thought and philosophy.
</item 15>

<item 16>
Cult MTL
Cult MTL is an English language arts, culture and news website and monthly print publication, based in Montreal, Quebec, Canada.

 Its first print edition appeared on 7 September 2012.

 It was created only a few months after Montreal's last English-language alternative weekly, "Montreal Mirror", was unceremoniously closed by its parent
company, Quebecor.

 The founding editor's of "Cult MTL" were also involved with the "Mirror".

 In August 2013 the print version of the magazine was started.
</item 16>

<item 17>
Marcel J. Melançon
Marcel J. Mélançon is a Canadian philosopher and scientist.

 He was born in Saint-Barnabé, Quebec, in 1938, and is mostly known for his book on the French philosopher Albert Camus "Albert Camus, An Analysis of his
thought" (Albert Camus.

 Analyse de sa pensée).

 He has mostly worked together with the biologist Richard D. Lambert.
</item 17>

<item 18>
The Decadent Movement, originating in late-19th-century France, prized excess, artificiality, perversion, skepticism, and creativity over nature and logic; key
examples include Rops and Huysmans’s *Against Nature*. In 1959 Camus adapted Dostoyevsky’s *The Possessed*, directing an acclaimed, technically ambitious
four-hour production. Ionesco, a Romanian-French absurdist playwright, explored human insignificance in works including *The Lesson*, *
</item 18>

<item 19>
Christian de la Mazière
Christian de la Mazière (August 22, 1922 in Tunis – February 15, 2006) was a journalist and member of the Charlemagne Division of the Waffen SS.

 He is known for discussing his role in the documentary "The Sorrow and the Pity" and also wrote a book titled "The Captive Dreamer".

 At the start of the war, he served in the French Army and was later retained in the military of Vichy France until 1942.

 After being discharged, he worked for the fascist newspaper "Le Pays Libre", joining the Charlemagne Division just before the Liberation of Paris in 1944.

 He was taken prisoner in Pomerania by Polish forces in the Red Army.
</item 19>

<item 20>
Herbert Lottman
Herbert Lottman (August 16, 1927, Brooklyn - August 27, 2014, Paris) was an American author who specialized in writing biographies on French subjects.

 An influential biographer, he published 17 biographies, 15 of which were related to French culture, commerce, or politics; including works on Albert Camus,
Colette, Gustave Flaubert, Henri Philippe Pétain, Jules Verne, and the Rothschild banking family of France.

 He wrote that, just before dying, Albert Camus was pledged to marry.

 Camus's estate tried to block his book, partly because of this controversial statement.
</item 20>
=== END ITEM id=41a866f26cdf33a5 ===

=== ITEM id=f8b3b51307258bd6 ===
Gold sentences and facts:
Sentence 0: Due to the high salinity , very few fish species can tolerate living in the Salton Sea . Introduced tilapia are the main fish that can tolerate the high salinity levels and pollution . Other freshwater fish species live in the rivers and canals that feed the Salton Sea , including threadfin shad , carp , red shiner , channel catfish , white catfish , largemouth bass , mosquitofish , sailfin molly , and the vulnerable desert pupfish .
  Fact 0.0: Due to the high salinity, very few fish species can tolerate living in the Salton Sea.
  Fact 0.1: Introduced tilapia are the main fish that can tolerate the high salinity levels and pollution.
  Fact 0.2: Other freshwater fish species live in the rivers and canals that feed the Salton Sea.
  Fact 0.3: Threadfin shad live in the rivers and canals that feed the Salton Sea.
  Fact 0.4: Carp live in the rivers and canals that feed the Salton Sea.
  Fact 0.5: Red shiner live in the rivers and canals that feed the Salton Sea.
  Fact 0.6: Channel catfish live in the rivers and canals that feed the Salton Sea.
  Fact 0.7: White catfish live in the rivers and canals that feed the Salton Sea.
  Fact 0.8: Largemouth bass live in the rivers and canals that feed the Salton Sea.
  Fact 0.9: Mosquitofish live in the rivers and canals that feed the Salton Sea.
  Fact 0.10: Sailfin molly live in the rivers and canals that feed the Salton Sea.
  Fact 0.11: Desert pupfish live in the rivers and canals that feed the Salton Sea.
  Fact 0.12: Desert pupfish are vulnerable.

Retrieved items:
<item 1>
Salton Sea
. Bulletin of the Seismological Society of America . 98 ( 4 ) : 1720 -- 29 . Bibcode : 2008BuSSA ... 98.1720 L . doi : 10.1785 / 0120070252 . Jump up ^
https://www2.usgs.gov/saltonsea/saltonWorkshops/eutrofin.pdf Jump up ^ U.S. Fish & Wildlife Service ( 2008 ) . `` Sonny Bono Salton Sea National Wildlife Refuge
: Wildlife List '' ( PDF ) . Jump up ^ Morrison , Patt ( September 17 , 2014 ) `` A persuasive case for saving the Salton Sea , California 's biggest lake ''
Los Angeles Times Interview with Tim Krantz Jump up ^ `` ca.audubon.org '' ( PDF ) . Jump up ^ `` Ross 's Gull -- 2006 '' . www.southwestbirders.com . Retrieved
2017 - 12 - 12 . Jump up ^ Dudek and ICF International ( 2012 ) . Desert Renewable Energy Conservation Plan ( DRECP ) Baseline Biology Report .
</item 1>

<item 2>
Salton Sea
Originally , it was feared that the waterfall would recede upstream to the true main path of the Colorado , becoming up to 100 to 300 feet ( 30 to 91 m ) high ,
at which point it would be practically impossible to fix the problem . Salton Sea As the basin filled , the town of Salton , a Southern Pacific Railroad siding
, and Torres - Martinez Native American land were submerged . The sudden influx of water and the lack of any drainage from the basin resulted in the formation
of the Salton Sea . The U.S. Navy conducted a preliminary inspection of the Salton Sea in January 1940 , and the Salton Sea Test Base ( SSTB , run by Sandia
Labs ) was initially commissioned as the Naval Auxiliary Air Station , Salton Sea , in October 1942 . The SSTB , just to the south - east of Salton City ,
originally functioned as an operational and training base for seaplanes .
</item 2>

<item 3>
Salton Sea
Many of the species of fish that lived in the sea have been killed off by the combination of pollutants , salt levels , and algal blooms . Dead fish have been
known to wash up in mass quantities on the beaches . The smell of the lake , combined with the stench of the decaying fish , also contributed to the decline of
the tourist industry around the Salton Sea . Many people now visit the Salton Sea and the surrounding settlements to explore the abandoned structures . The town
of Niland is 1.5 miles ( 3 km ) southeast of the sea , with a population of 1,006 . Evidence of geothermal activity is also visible . Mudpots and mud volcanoes
are found on the eastern side of the Salton Sea . A number of geothermal electricity generation plants are located along the southeastern shore of the Salton
Sea in Imperial County . The US Geological Survey describes the smell as `` objectionable '' , `` noxious '' , `` unique '' , and `` pervasive '' .
</item 3>

<item 4>
Salton Sea
The lake 's salinity , about 56 grams per litre ( 9.0 oz / imp gal ) , is greater than that of the waters of the Pacific Ocean ( 35 g / l ( 5.6 oz / imp gal ) )
, but less than that of the Great Salt Lake ( which ranges from 50 to 270 g / l ( 8.0 to 43.3 oz / imp gal ) ) . Recently , the concentration has been
increasing at a rate of about 3 % per year . About 4,000,000 short tons ( 3.6 × 10 kg ) of salt are deposited in the valley each year . Contents ( hide ) 1
History 1.1 History during the 1900s 1.2 Subsequent evolution 2 Ecology 2.1 Fish population 2.2 Avian population 3 Increasing salinity 3.1 Remediation efforts
3.1. 1 Past efforts and proposals for a sea level canal 3.1.
</item 4>

<item 5>
Salton Sea
Ecology ( edit ) See also : Sonny Bono Salton Sea National Wildlife Refuge § Wildlife Fish population ( edit ) Due to the high salinity , very few fish species
can tolerate living in the Salton Sea . Introduced tilapia are the main fish that can tolerate the high salinity levels and pollution . Other freshwater fish
species live in the rivers and canals that feed the Salton Sea , including threadfin shad , carp , red shiner , channel catfish , white catfish , largemouth
bass , mosquitofish , sailfin molly , and the vulnerable desert pupfish . Avian population ( edit ) The Salton Sea has been termed a `` crown jewel of avian
biodiversity '' by Dr. Milt Friend of the Salton Sea Science Office . Over 400 species have been documented at the Salton Sea . The most diverse and probably
the most significant populations of bird life in the continental United States are hosted , rivaled only by Big Bend National Park in Texas . It supports 30 %
of the remaining population of the American white pelican . The Salton Sea is also a major resting stop on the Pacific Flyway .
</item 5>

<item 6>
Salton Sea
In the late 1990s , the Salton Sea Authority , a local joint powers agency , and the US Bureau of Reclamation began efforts to evaluate and develop an
alternative to save the Salton Sea . A draft Environmental Impact Report / Environmental Impact Statement , which did not specify a preferred alternative , was
released for public review in 2000 . Since that time , the Salton Sea Authority has developed a preferred concept that involves the construction of a large dam
that would impound water to create a marine sea in the northern and southern parts of the sea and along the western edge . Satellite image of the Salton Sea
with surrounding developments Many other concepts have been proposed , including piping water from the sea to a wetland in Mexico , Laguna Salada , as a means
of salt export , and one by Aqua Genesis Ltd to bring in seawater from the Gulf of California , desalinate it at the sea using available geothermal heat , and
sell the water to pay for the plan .
</item 6>

<item 7>
Salton Sea
Fertilizer runoffs have resulted in eutrophication , with large algal blooms and elevated bacterial levels . By 2014 , large swaths of lake bed were exposed and
salt levels drastically increased due to mandated water transfers to metropolitan areas along the coast and other factors , limiting the water inflow . Besides
the resulting fish kills , the shrinking lake interrupts the bird migration , causes dust clouds , and impacts local tourism negatively . Remediation efforts (
edit ) Past efforts and proposals for a Sea level canal ( edit ) Map of New River and Alamo River courses Alternatives for `` saving '' the Salton Sea have been
evaluated since 1955 . The New River passes from Mexicali , Baja California , to the Imperial Valley , and on to the Salton Sea . Much of the current interest
in the sea was sparked in the 1990s by Congressman Sonny Bono . His widow , Mary Bono Mack , elected to fill his seat , has continued to be interested in the
Salton Sea , as has Representative Jerry Lewis of Redlands . In 1998 , the Sonny Bono Salton Sea Restoration Project was named for the politician .
</item 7>

<item 8>
Salton Sea
depth 43 ft ( 13 m ) Water volume 6,000,000 acre ⋅ ft ( 7.4 km ) Surface elevation − 236 ft ( − 71.9 m ) ( below sea level ) Settlements Bombay Beach , Desert
Beach , Desert Shores , Salton City , Salton Sea Beach , North Shore References U.S. Geological Survey Geographic Names Information System : Salton Sea Map of
the Salton Sea drainage area The Salton Sea is a shallow , saline , endorheic rift lake located directly on the San Andreas Fault , predominantly in California
's Imperial and Coachella valleys . The lake occupies the lowest elevations of the Salton Sink in the Colorado Desert of Imperial and Riverside Counties in
Southern California . Its surface is 236.0 ft ( 71.9 m ) below sea level as of January 2018 . The deepest point of the sea is 5 ft ( 1.5 m ) higher than the
lowest point of Death Valley . The sea is fed by the New , Whitewater , and Alamo rivers , as well as agricultural runoff , drainage systems , and creeks .
</item 8>

<item 9>
Salton Sea
1 Past efforts and proposals for a sea level canal 3.1. 2 State restoration plan 4 Earthquake geology 5 Water temperature 6 In popular culture 7 See also 8
References 9 Further reading 10 External links History ( edit ) The area was once part of a vast inland sea that covered a large area of Southern California .
Geologists estimate that for three million years , at least through all the years of the Pleistocene glacial age , a large delta was deposited by the Colorado
River in the southern region of the Imperial Valley . Eventually , the delta reached the western shore of the Gulf of California , creating a barrier that
separated the area of the Salton Sea from the northern reaches of the Gulf . Were it not for this barrier the entire Salton Sink along with the Imperial Valley
would be submerged as the Gulf would extend as far north as Indio . Since the exclusion of the ocean , the Salton Basin has over the ages been alternately a
freshwater lake , an increasingly saline endorheic lake , and a dry desert basin , depending on river flows and the balance between inflow and evaporative loss
.
</item 9>

<item 10>
Salton Sea
San Diego County Water Authority . Retrieved 2014 - 10 - 14 . Jump up ^ See http://www.usbr.gov/lc/region/programs/SaltonSea_2004-2014.xlsx , linked at
https://www2.usgs.gov/saltonsea/monitoring.html Jump up ^ Khaled M. Bali ( 5 October 2013 ) . `` Salton Sea and Salinity '' . UC Davis , Cooperative Extension
Imperial County . Retrieved 2015 - 06 - 29 . The salinity of the Pacific Ocean is approximately 35,000 mg / l ( 1 ppm = 1 mg / l ) . Colorado River water
salinity is about 650 -- 700 mg / L. Salton Sea salinity is about 44,000 mg / L , that is approximately 4.4 % salt . The amount of salts that is deposited in
the Imperial Valley agricultural land with irrigation water is approximately four million tons of salts annually . Jump up ^ Alles , DL ( 2007 - 08 - 06 ) . ``
Geology of the Salton Trough '' ( PDF ) .
</item 10>

<item 11>
Salton Sea
Salton Sea - wikipedia Salton Sea Jump to : navigation , search For other uses , see Salton Sea ( disambiguation ) . Salton Sea Location Colorado Desert
Imperial and Riverside Counties , California , U.S. Coordinates 33 ° 18 ′ N 115 ° 48 ′ W ﻿ / ﻿ 33.3 ° N 115.8 ° W ﻿ / 33.3 ; - 115.8 Coordinates : 33 ° 18 ′ N
115 ° 48 ′ W ﻿ / ﻿ 33.3 ° N 115.8 ° W ﻿ / 33.3 ; - 115.8 Type Endorheic rift lake Primary inflows Alamo River New River Whitewater River Primary outflows None
Catchment area 8,360 square miles ( 21,700 km ) Basin countries United States , Mexico Surface area 343 sq mi ( 889 km ) Max .
</item 11>

<item 12>
Salton Sea
The Salton Sea is also a major resting stop on the Pacific Flyway . On 18 November 2006 , a Ross 's gull , a high Arctic bird , was sighted and photographed
there . Increasing salinity ( edit ) Dead fish on the western shore of Salton City The lack of an outflow means the Salton Sea does not have a natural
stabilization system ; it is very dynamic . Fluctuations in the water level caused by variations in agricultural runoff , the ancient salt deposits in the lake
bed , and the relatively high salinity of the inflow feeding the sea are all causing ever - increasing salinity . The body was initially a freshwater lake , but
by the 1960s its rising salinity had begun to jeopardize some of the species in it . With a salinity now exceeding 5.0 % w / v ( saltier than seawater ) , most
species of fish can no longer survive there . A freshwater fish notable for its ability to withstand the rising salinity of the Salton Sea , the desert pupfish
, can survive salinities ranging from 0.0 % to 7.0 % .
</item 12>

<item 13>
Salton Sea
`` Salt Creek '' first appeared on a map in 1867 and `` Salton Station '' is on a railroad map from 1900 , although this place had been there as a rail stop
since the late 1870s . Until the advent of the modern sea , the Salton Sink was the site of a major salt - mining operation . History during the 1900s ( edit )
Original caption : Dry Bed of Colorado River Below Imperial Intake ( ... ) River Diverted Into Imperial Canal In 1900 , the California Development Company began
construction of irrigation canals to divert water from the Colorado River into the Salton Sink , a dry lake bed . After construction of these irrigation canals
, the Salton Sink became fertile for a time , allowing farmers to plant crops . Within two years , the Imperial Canal became filled with silt from the Colorado
River . Engineers tried to alleviate the blockages to no avail . In 1905 , heavy rainfall and snowmelt caused the Colorado River to swell , overrunning a set of
headgates for the Alamo Canal .
</item 13>

<item 14>
Salton Sea
`` Geology of the Salton Trough '' ( PDF ) . Biology Department . Western Washington University . Retrieved 2010 - 06 - 06 . Jump up ^ Singer E. `` Ancient Lake
Cahuilla -- Geology of the Imperial Valley '' . Archived from the original on June 1 , 2009 . Retrieved 2009 - 07 - 10 . ^ Jump up to : Pat Laflin ( 29 July
2003 ) . `` The Salton Sea : California 's Overlooked Treasure '' ( PDF ) . Coachella Valley Historical Society . pp. 21 -- 26 . Retrieved 11 February 2015 .
Jump up ^ `` Carpelan , Lars H. History of the Salton Sea '' ( PDF ) . Jump up ^ The Salton Sea -- Its Beginnings . Accessed 2010 - 06 - 14 Jump up ^ `` The
Salton Sea : California 's Overlooked Treasure , Chapter 4 '' .
</item 14>

<item 15>
Salton Sea
Surface water temperature ( Sandy Beach ) Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec 57 ° F 14 ° C 57 ° F 14 ° C 64 ° F 18 ° C 72 ° F 22 ° C 77 ° F 25 ° C
82 ° F 28 ° C 90 ° F 32 ° C 91 ° F 33 ° C 86 ° F 30 ° C 81 ° F 27 ° C 72 ° F 22 ° C 61 ° F 17 ° C In popular culture ( edit ) An abandoned boat stuck in the
ground , close to the west coast marina of the Salton Sea Films The documentary Plagues & Pleasures on the Salton Sea ( which premiered at the 2004 Slamdance
Film Festival and , with the addition of John Waters as narrator , premiered at the Provincetown International Film Festival in Massachusetts and opened in
select theaters on February 24 , 2006 ) , covers the first 100 years of the Salton Sea , along with the environmental issues and offbeat residents of the region
.
</item 15>

<item 16>
Salton Sea
Greenfield S ( Winter 2006 ) . `` A Lake by Mistake '' . Invention & Technology . 21 ( 3 ) . Archived from the original on September 6 , 2008 . Setmire , James
G. , et al. ( 1993 ) . Detailed study of water quality , bottom sediment , and biota associated with irrigation drainage in the Salton Sea area , California ,
1988 -- 90 ( Water - Resources Investigations Report 93 - 4014 ) . Sacramento , Calif. : U.S. Department of the Interior , U.S. Geological Survey . Setmire ,
James G. , Wolfe , John C. , and Stroud , Richard K. ( 1990 ) . Reconnaissance investigation of water quality , bottom sediment , and biota associated with
irrigation drainage in the Salton Sea area , California , 1986 -- 87 ( Water - Resources Investigations Report 89 - 4102 ) . Sacramento , Calif. : U.S.
Department of the Interior , U.S. Geological Survey . Sperry RL ( Winter 1975 ) .
</item 16>

<item 17>
Salton Sea
Geological Survey . Sperry RL ( Winter 1975 ) . `` When the Imperial Valley Fought for its Life '' . Journal of San Diego History . 21 ( 1 ) . GoogleBooks.com :
The Salton Sea : An account of Harriman 's fight with the Colorado River deBuys , William and Myers , Joan ( 1999 ) , `` Salt Dreams : Land and Water in Low -
down California '' , University of New Mexico Press , Albuquerque , ISBN 0 - 8263 - 2126 - 7 Metzler , Chris and Springer , Jeff ( 2006 ) . Plagues & Pleasures
on the Salton Sea , Tilapia Film -- history of the Salton Sea , and interviews with residents and naturalists . Stevens , Joseph E. Hoover Dam . University of
Oklahoma Press , 1988 . details on the Salton Sea disaster Stringfellow , Kim Greetings from the Salton Sea : Folly and Intervention in the Southern California
Landscape , 1905 -- 2005 . Columbia College Chicago Press , 2005 .
</item 17>

<item 18>
Salton Sea
The resulting outflow overwhelmed the engineered canal , and the river flowed into the Salton Basin for two years , filling the historic dry lake bed and
creating the modern sea , before repairs were completed . While it varies in dimensions and area with fluctuations in agricultural runoff and rainfall , the
Salton Sea is about 15 miles ( 24 km ) by 35 miles ( 56 km ) . With an estimated surface area of 343 square miles ( 890 km ) or 350 square miles ( 910 km ) ,
the Salton Sea is the largest lake in California . The average annual inflow is less than 1,200,000 acre feet ( 1.5 km ) , which is enough to maintain a maximum
depth of 43 feet ( 13 m ) and a total volume of about 6,000,000 acre feet ( 7.4 km ) . However , due to changes in water apportionments agreed upon for the
Colorado River under the Quantification Settlement Agreement of 2003 , the overall water level of the sea is expected to decrease significantly between 2013 and
2021 .
</item 18>

<item 19>
Salton Sea
A lake exists only during times it is replenished by the rivers and rainfall , a cycle that has repeated itself many times over hundreds of thousands of years ,
perhaps cycling every 400 to 500 years . Evidence that the basin was occupied periodically by multiple lakes includes wave - cut shorelines at various
elevations preserved on the hillsides of the east and west margins of the present lake , the Salton Sea . These indicate that the basin was occupied
intermittently as recently as a few hundred years ago . The last of the Pleistocene lakes to occupy the basin was Lake Cahuilla , also periodically identified
on older maps as Lake LeConte or the Blake Sea , after American professor and geologist William Phipps Blake . Throughout the Spanish period of California 's
history , the area was referred to as the `` Colorado Desert '' after the Colorado River . In a railroad survey completed in 1855 , it was called `` the Valley
of the Ancient Lake '' . On several old maps from the Library of Congress , it has been found labeled `` Cahuilla Valley '' ( after the local Native American
tribe ) and `` Cabazon Valley '' ( after a local Native American chief -- Chief Cabazon ) .
</item 19>

<item 20>
Salton Sea
Additional activities at the base have included experimental testing of solidfuel plane - launched rockets , jet - assist take - off testing , aeroballistic
testing of inert atomic weapon test units at land and marine target areas , training bombing at marine targets , testing of the effects of long - term storage
on atomic weapons , testing of the parachute landing systems of the Project Mercury space capsules , parachute training and testing , and military training
exercises . The base was abandoned in 1978 . The continuing intermittent flooding of the Imperial Valley from the Colorado River led to the idea of the need for
a dam on the Colorado River for flood control . Subsequent evolution ( edit ) A gaseous mud volcano The Salton Sea had some success as a resort area , with
Salton City , Salton Sea Beach , and Desert Shores , on the western shore and Desert Beach , North Shore , and Bombay Beach , built on the eastern shore in the
1950s . However , many of the settlements substantially shrank in size , or have been abandoned , mostly due to the increasing salinity and pollution of the
lake over the years from agricultural runoff and other sources .
</item 20>
=== END ITEM id=f8b3b51307258bd6 ===
