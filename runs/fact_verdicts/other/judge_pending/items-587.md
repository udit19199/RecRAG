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

This file has 5 items.

=== ITEM id=f823ae5062501a5e ===
Gold sentences and facts:
Sentence 0: Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
  Fact 0.0: The Spanish name of Teide National Park is 'Parque nacional del Teide'.
  Fact 0.1: Teide National Park is a national park.
  Fact 0.2: Teide National Park is located in Tenerife.
  Fact 0.3: Tenerife is in the Canary Islands, Spain.
Sentence 1: Garajonay National Park (Spanish: "Parque nacional de Garajonay" , ] ) is located in the center and north of the island of La Gomera, one of the Canary Islands (Spain).
  Fact 1.0: The Spanish name of Garajonay National Park is 'Parque nacional de Garajonay'.
  Fact 1.1: Garajonay National Park is located in the center of the island of La Gomera.
  Fact 1.2: Garajonay National Park is located in the north of the island of La Gomera.
  Fact 1.3: La Gomera is one of the Canary Islands in Spain.

Retrieved items:
<item 1>
Landes de Gascogne Regional Natural Park
Landes de Gascogne Regional Natural Park (French: "Parc naturel régional des Landes de Gascogne") is a protected area of pine forest, wetland and oceanic
coastline located in the Aquitaine region of southwestern France.
</item 1>

<item 2>
Moel y Gydros
Moel y Gydros (English: Bare Hill of Gydros ) is a hill located just outside the Snowdonia National Park on the Gwynedd / Conwy border in North Wales.

 The B4501, Frongoch to Cerrigydrudion road skirts the hills lower slopes.
</item 2>

<item 3>
Enagás
Enagás, S.A. (] , originally an initialism for Empresa Nacional del Gas) is a Spanish energy company and European TSO, which owns and operates the nation's gas
grid.

 The firm also owns four liquefied natural gas regasification terminals in the country, at Huelva, Barcelona, Cartagena and Gijon.

 In addition, it owns 50% of the plant BBG (Bilbao) and 100% of Gascan.

 The chairman of Enagás is Antonio Llardén Carratalá and his Chief Executive Officer is Marcelino Oreja Arburúa.

 The firm's headquarters are located in Madrid.

 Apart from Spain, Enagás has presence in Mexico, Perú, Chile, Sweden and in the Trans Adriatic Pipeline (TAP) European project.
</item 3>

<item 4>
Garajonay National Park, on La Gomera in Spain, covers 40 km², spans six municipalities, and became a national park in 1981 and UNESCO World Heritage Site in
1986. Bulgaria’s Pirin National Park covers 403.56 km², reaches 2,914 m at Vihren, and has been protected since 1962 and UNESCO-listed since 1983. Spain’s
Guadarrama National Park protects nearly 34,000
</item 4>

<item 5>
Teide National Park
Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
</item 5>

<item 6>
Garajonay National Park
Garajonay National Park (Spanish: "Parque nacional de Garajonay" , ] ) is located in the center and north of the island of La Gomera, one of the Canary Islands
(Spain).

 It was declared a national park in 1981 and a World Heritage Site by UNESCO in 1986.

 It occupies 40 km (15 sq mi) and it extends into each of the six municipalities on the island.
</item 6>

<item 7>
Adenocarpus viscosus
Adenocarpus viscosus is a shrubby species of flowering plant in the legume family Fabaceae, subfamily Faboideae.

 It is endemic to the Canary Islands where it is known locally as Codeso del Pico.

 It can be found above 1800 m on two of the islands, La Palma in Caldera de Tabouriente and Tenerife where it is a dominant shrub in Teide National Park and
occurs in parts of Corona Forestal Nature Park and Reserva Especial de las Palomas.
</item 7>

<item 8>
Training centre for release of the Atma-energy
Training centre for release of the Atma-energy (German: "Trainingszentrum zur Freisetzung der Atmaenergie"), also known as "Atman Foundation", was a new
religious movement active mainly on the island of Tenerife and in Germany.

 This sect was originally a splinter group of the Brahma Kumaris and is known for a police and media scare in which an alleged attempt to commit ritual suicide
took place in Teide National Park in Tenerife.

 The group believed in the end of the world but according to the religious studies scholar Georg Schmid and the sociologist Massimo Introvigne had no intention
of collective suicide.
</item 8>

<item 9>
Roque Cinchado
The Roque Cinchado is a rock formation, regarded as emblematic of the island of Tenerife (Canary Islands, Spain).

 It lies within the Teide National Park (a World Heritage Site) in the municipality of La Orotava, near the volcano of the same name, in the heart of the
island.

 The Roque Cinchado is one of the largest in the world by altitude, for the entire park totals more than 2000 metres.
</item 9>

<item 10>
Tenerife
Tenerife ( ; ] ) is the largest and most populated island of the seven Canary Islands.

 It is also the most populated island of Spain, with a land area of 2034.38 km2 and 898,680 inhabitants, 43 percent of the total population of the Canary
Islands.

 Tenerife is the largest and most populous island of Macaronesia.
</item 10>

<item 11>
North Cascades National Park
North Cascades National Park is a U.S. National Park located in the state of Washington.

 The park is the largest of the three National Park Service units that comprise the North Cascades National Park Service Complex.

 Several national wilderness areas and British Columbia parkland adjoin the National Park.

 The park features rugged mountain peaks and protects portions of the North Cascades range.
</item 11>

<item 12>
Church of the Guanche People
The Church of the Guanche People (Spanish: "Iglesia del Pueblo Guanche" ) is a religious organisation, founded in 2001 in the city of San Cristóbal de La Laguna
(Tenerife, Canary Islands, Spain).

 It aims to perpetuate and spread the pagan religion of the ancient Guanche people.
</item 12>

<item 13>
Alpine National Park (Victoria): 646,000 ha, Australia’s largest; includes Mount Bogong (1,986 m), borders Kosciuszko NP, and joined the Australian National
Heritage List in 2008. Tweed Volcano: 23-million-year-old NSW shield volcano; erosion formed the Southern Hemisphere’s largest caldera. Barry Way: remote 170-km
alpine route from Jindabyne to Buchan, partly unsealed and seasonally hazardous. Broken Hill
</item 13>

<item 14>
Komodo National Park
Komodo National Park is a national park in Indonesia located within the Lesser Sunda Islands in the border region between the provinces of East Nusa Tenggara
and West Nusa Tenggara.

 The park includes the three larger islands Komodo, Padar and Rinca, and 26 smaller ones, with a total area of 1,733 km (603 km of it land).

 The national park was founded in 1980 to protect the Komodo dragon, the world's largest lizard.

 Later it was dedicated to protecting other species, including marine species.

 In 1991 the national park was declared a UNESCO World Heritage Site.
</item 14>

<item 15>
Great Smoky Mountains National Park
Great Smoky Mountains National Park is a United States National Park and UNESCO World Heritage Site that straddles the ridgeline of the Great Smoky Mountains,
part of the Blue Ridge Mountains, which are a division of the larger Appalachian Mountain chain.

 The border between Tennessee and North Carolina runs northeast to southwest through the centerline of the park.

 It is the most visited national park in the United States with over 11.3 million recreational visitors in 2016.

 On its route from Maine to Georgia, the Appalachian Trail also passes through the center of the park.

 The park was chartered by the United States Congress in 1934 and officially dedicated by President Franklin Delano Roosevelt in 1940.
</item 15>

<item 16>
Cay (volcano)
Cay is a stratovolcano in the South Volcanic Zone of the Andes in Aysén del General Carlos Ibáñez del Campo Region, Chile.

 The volcano is located 15 km northeast of the larger Maca Volcano and about 230 km of the Chile Trench at the intersection of NW-SE and NE-SW faults of the
Liquiñe-Ofqui Fault Zone.

 The volcano is composed from basalt and dacite and there is no evidence of Holocene activity.

 Below 1000m, several parasitic cones lie on the southwest flank of the volcano.
</item 16>

<item 17>
Guadarrama National Park
Sierra de Guadarrama National Park (in Spanish: "Parque Nacional de la Sierra de Guadarrama") is a national park in Spain, covering nearly 34,000 hectares, the
fifth largest in Spain's national parks system.

 The Guadarrama mountain range ("Sistema Central") contains some ecologically valuable areas, located in the Community of Madrid and Castile and León (provinces
of Segovia and Ávila).

 The law that regulates the recently approved national park was published in the BOE in  26, 2013 (2013--) .
</item 17>

<item 18>
Hermigua
Hermigua is a town and a municipality in the northeastern part of La Gomera in the province of Santa Cruz de Tenerife of the Canary Islands, Spain.

 It is located 12 km northwest of the island's capital, San Sebastián de la Gomera.

 The Garajonay National Park covers the southern part of the municipality.
</item 18>

<item 19>
Hermigua, on northeastern La Gomera, lies 12 km from the island capital; Garajonay National Park covers its south. Tenerife, the Canaries’ largest and most
populous island, contains Teide National Park and the emblematic Roque Cinchado. Guanche mummies preserve pre-Spanish indigenous remains; a Guanche pagan
organization was founded in La Laguna in 2001. Chile’s Cay is an apparently inactive stratovolcano; Penco
</item 19>

<item 20>
Badiar National Park
Badiar National Park (French: "Parc National du Badiar" ) is a national park in Guinea, on the border with Senegal and contiguous with Senegal's much larger
Niokolo-Koba National Park.

 It was established on 30 May 1985 (by ordonnance N°124/PRG/85), partly in response to Senegal's concern about poaching in Niokolo-Koba National Park.

 Badiar is an International Union for Conservation of Nature Category II park.
</item 20>
=== END ITEM id=f823ae5062501a5e ===

=== ITEM id=9b087972e70f5399 ===
Gold sentences and facts:
Sentence 0: Leitneria floridana (corkwood), the sole species in the genus Leitneria, is a deciduous dioecious shrub or small tree, found only in the southeastern United States states of Arkansas, Florida, Georgia, Missouri and Texas.
  Fact 0.0: Leitneria floridana is also called corkwood.
  Fact 0.1: Leitneria floridana is the sole species in the genus Leitneria.
  Fact 0.2: Leitneria floridana is a deciduous dioecious shrub or small tree.
  Fact 0.3: Leitneria floridana is found only in the southeastern United States states of Arkansas, Florida, Georgia, Missouri and Texas.
Sentence 1: Tricyrtis is a genus of Asian flowering plants in the lily family, with approximately 20 known species.
  Fact 1.0: Tricyrtis is a genus of Asian flowering plants.
  Fact 1.1: Tricyrtis is in the lily family.
  Fact 1.2: Tricyrtis has approximately 20 known species.

Retrieved items:
<item 1>
Stephanocereus
Stephanocereus is genus of cactus from Brazil, related to "Arrojadoa".

 This genus was monotypic until "Pilosocereus luetzelburgii" was included here, resulting in the combination "Stephanocereus luetzelburgii".
</item 1>

<item 2>
Zygotritonia
Zygotritonia is a genus of herbaceous, perennial and bulbous plants in the Iris family (Iridaceae).

 It contains four species distributed in Tropical Africa.

 The genus name is derived from the word zygomorphic (meaning bilabiate), and the apparent resemblance to some species in the genus "Tritonia".
</item 2>

<item 3>
Nepenthes
Nepenthes ( ), also known as tropical pitcher plants, is a genus of carnivorous plants in the monotypic family Nepenthaceae.

 The genus comprises roughly 150 species, and numerous natural and many cultivated hybrids.

 They are mostly liana-forming plants of the Old World tropics, ranging from South China, Indonesia, Malaysia and the Philippines; westward to Madagascar (two
species) and the Seychelles (one); southward to Australia (three) and New Caledonia (one); and northward to India (one) and Sri Lanka (one).

 The greatest diversity occurs on Borneo, Sumatra, and the Philippines, with many endemic species.

 Many are plants of hot, humid, lowland areas, but the majority are tropical montane plants, receiving warm days but cool to cold, humid nights year round.

 A few are considered tropical alpine, with cool days and nights near freezing.

 The name "monkey cups" refers to the fact that monkeys have been observed drinking rainwater from these plants.
</item 3>

<item 4>
Leycesteria
Leycesteria is a genus of flowering plants in the honeysuckle family Caprifoliaceae, native to temperate Asia in the Himalaya and southwestern China.
</item 4>

<item 5>
Lepidozamia
Lepidozamia is a genus of two species of cycad, both endemic to Australia.

 The name, derived from the Greek word lepidos, meaning scaly, refers to the scale-like structure of the stem and leaf bases.

 They are native to rainforest climates in eastern Queensland and eastern New South Wales.

 They have a chromosome number of 2n = 18.
</item 5>

<item 6>
Tritonia (plant)
Tritonia (flame freesia) is a genus of flowering plants in the iris family first described as a genus in 1802.

 They are naturally distributed across southern Africa, with a high concentration of species in Cape Province of western South Africa.

 The genus is closely related to the genus "Ixia".
</item 6>

<item 7>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 7>

<item 8>
Tricyrtis
Tricyrtis is a genus of Asian flowering plants in the lily family, with approximately 20 known species.

 The species are commonly known in English as toad lilies.

 The genus has a native range from the Himalayas to eastern Asia, including China, Japan, Philippines and Taiwan, and a few species are cultivated for their
ornamental qualities in other parts of the world.
</item 8>

<item 9>
Leitneria
Leitneria floridana (corkwood), the sole species in the genus Leitneria, is a deciduous dioecious shrub or small tree, found only in the southeastern United
States states of Arkansas, Florida, Georgia, Missouri and Texas.
</item 9>

<item 10>
Hemigraphis
Hemigraphis is a genus of plants in the family Acanthaceae, consisting of about 30 species native to tropical Asia.

 "Hemigraphis" is sometimes included in the genus "Strobilanthes"
</item 10>

<item 11>
Cassiope
Cassiope is a genus of 9-12 small shrubby species in the family Ericaceae.

 They are native to the Arctic and north temperate montane regions.

 The genus is named after Cassiopeia of Greek mythology.

 Common names, shared with several other similar related genera, include heather and heath.

 They have scale-like leaves lying against the stems, and produce solitary bell-shaped flowers in late spring.

 Though hardy, flowers can be damaged by late frosts.
</item 11>

<item 12>
Traubiinae
Traubiinae is a subtribe of plants classified under the tribe Hippeastreae.

 It belongs to the subfamily Amaryllidoideae of the Amaryllis family (Amaryllidaceae).
</item 12>

<item 13>
Harrimanella
Harrimanella is a genus of flowering plant in the heath family Ericaceae, with a single species, Harrimanella hypnoides, also known as moss bell heather.

 It was originally named Cassiope hypnoides by Linnaeus (1737) in his Flora Lapponica, but "Harrimanella hypnoides" is now the accepted name at ITIS.

 The species name "hypnoides" means 'like "Hypnum" ', which is a genus mosses.
</item 13>

<item 14>
Ericaceae
The Ericaceae are a family of flowering plants, commonly known as the heath or heather family, found most commonly in acid and infertile growing conditions.

 The family is large, with c. 4250 known species spread across 124 genera, making it the 14th most species-rich family of flowering plants.

 The many well-known and economically important members of the Ericaceae include the cranberry, blueberry, huckleberry, rhododendron (including azaleas), and
various common heaths and heathers ("Erica", "Cassiope", "Daboecia", and "Calluna" for example).
</item 14>

<item 15>
Lithocarpus
Lithocarpus is a genus in the beech family Fagaceae, differing from "Quercus" in the erect spikes of insect-pollinated male flowers and the short styles with
punctate stigmas on the female flowers.

 The World Checklist (see link below) accepts 334 species, though some other texts suggest as few as 100 species.

 About 100 Asian species of the genus were formerly treated in the genus "Pasania".

 All are native to east and southeast Asia.

 These Asian species do not have a well-known English vernacular name, though the generic term stone oak has been proposed.
</item 15>

<item 16>
Lithocarpus crassinervius
Lithocarpus crassinervius is a species of plant in the Fagaceae family.

 It is a tree endemic to Java in Indonesia.

 It is an endangered species threatened by habitat loss.
</item 16>

<item 17>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 17>

<item 18>
Tritoniopsis
Tritoniopsis is a genus of flowering plants in the family Iridaceae, first described as a genus in 1926.

 The entire genus is endemic to Cape Province in South Africa.

 The genus name refers to the African genus "Tritonia" and is combined with the Greek word "opsis", meaning "look-alike".
</item 18>

<item 19>
Cassytha
Cassytha is a genus of some two dozen species of obligately parasitic vines in the family Lauraceae.

 Superficially, and in some aspects of their ecology, they closely resemble plants in the unrelated genus "Cuscuta", the dodders.

 When fruit and flowers are absent in the field, the physical resemblance is so close that few people without technical training can tell them apart.

 In this respect and in their ecology the two genera present a spectacular example of convergent evolution.

 In its divergence from habits typical of the Lauraceae, "Cassytha" also presents examples of mosaic evolution
</item 19>

<item 20>
Cyrtanthus
Cyrtanthus is a genus of perennial, herbaceous and bulbous plants in the family Amaryllidaceae, subfamily Amaryllidoideae.
</item 20>
=== END ITEM id=9b087972e70f5399 ===

=== ITEM id=1278108785920fce ===
Gold sentences and facts:
Sentence 0: Originally introduced as a classical tax system , in which companies were subject to tax on their profits and companies ' shareholders were also liable to income tax on the dividends that they received , the first major amendment to corporation tax saw it move to a dividend imputation system in 1973 , under which an individual receiving a dividend became entitled to an income tax credit representing the corporation tax already paid by the company paying the dividend . The classical system was reintroduced in 1999 , with the abolition of advance corporation tax and of repayable dividend tax credits . Another change saw the single main rate of tax split into three . Tax competition between jurisdictions reduced the main corporate tax rate from 28 % in 2008 - 2010 to a flat rate of 20 % as of April 2015 .
  Fact 0.0: Corporation tax was originally introduced as a classical tax system.
  Fact 0.1: Under the classical system, companies were subject to tax on their profits.
  Fact 0.2: Under the classical system, companies' shareholders were also liable to income tax on the dividends they received.
  Fact 0.3: The first major amendment to corporation tax moved it to a dividend imputation system in 1973.
  Fact 0.4: Under the 1973 dividend imputation system, an individual receiving a dividend became entitled to an income tax credit representing the corporation tax already paid by the company paying the dividend.
  Fact 0.5: The classical system was reintroduced in 1999.
  Fact 0.6: The 1999 reintroduction of the classical system came with the abolition of advance corporation tax.
  Fact 0.7: The 1999 reintroduction of the classical system came with the abolition of repayable dividend tax credits.
  Fact 0.8: Another change saw the single main rate of tax split into three.
  Fact 0.9: Tax competition between jurisdictions reduced the main corporate tax rate from 28% in 2008-2010.
  Fact 0.10: Tax competition between jurisdictions reduced the main corporate tax rate to a flat rate of 20% as of April 2015.

Retrieved items:
<item 1>
United Kingdom corporation tax
There was a matching reduction in the basic income tax rate on dividends to 10 % , while a new higher - rate of 32.5 % was introduced which led to an overall
effective 25 % tax rate for higher rate taxpayers on dividends ( after setting this `` notional '' tax credit against the tax liability ). While non-taxpayers
were no longer able to claim this amount from the treasury ( as opposed to taxpayers who could deduct it from their tax bill ) , the 20 % ACT ( which would have
previously been deducted from the dividend before payment ) was no longer levied . The abolition of ACT was actually one of the biggest tax grabs ever by a
Chancellor , as pension companies could no longer recover the tax paid on dividends ( along with pensioners and other reliant on the income ) . This now costs
over £ 10bn a year and was one of the factors that lead to the death of the final salary pension scheme . ( ref :
http://www.telegraph.co.uk/finance/personalfinance/pensions/10798785/True-cost-of-Labours-pension-tax-raid-and-others-since-Seventies.html ) .
</item 1>

<item 2>
United Kingdom corporation tax
Another change saw the single main rate of tax split into three . Tax competition between jurisdictions reduced the main corporate tax rate from 28 % in 2008 -
2010 to a flat rate of 20 % as of April 2015 . The UK government faced problems with its corporate tax structure , including European Court of Justice
judgements that aspects of it are incompatible with EU treaties . Tax avoidance schemes marketed by the financial sector have also proven an irritant , and been
countered by complicated anti-avoidance legislation . The complexity of the corporation tax system is a recognised issue . The Labour government , supported by
the Opposition parties , carried through wide - scale reform from the Tax Law Rewrite project , resulting in the Corporation Tax Act 2010 . The tax has slowly
been integrating generally accepted accounting practice , with the corporation tax system in various specific areas based directly on the accounting treatment .
Total net corporation tax receipts in 2014 - 15 were £ 43.0 billion , which was an increase of 7 % from £ 40.3 billion in 2013 - 14 .
</item 2>

<item 3>
United Kingdom corporation tax
The 1979 Conservative Budget of Geoffrey Howe cut the small companies ' rate to 40 % , followed by a further cut in the 1982 Budget to 38 % . The Budgets of
1983 -- 1988 saw sharp cuts in both main and small companies ' rates , falling to 35 % and 25 % respectively . Budgets between 1988 and 2001 brought further
falls to a 30 % main rate and 19 % small companies ' rates . From April 1983 to March 1997 the small companies ' rate was pegged to the basic rate of income tax
. During the 1980s there was briefly a higher rate of tax imposed for capital profits . Chancellor Gordon Brown 's 1999 Budget introduced a 10 % starting rate
for profits from £ 0 to £ 10,000 , effective from April 2000 . Marginal relief applied meaning companies with profits of between £ 10,000 and £ 50,000 paid a
rate between the starting rate and the small companies ' rate ( 19 % in 2000 ) .
</item 3>

<item 4>
United Kingdom corporation tax
This ensured that where a company paid below the small companies ' rate ( 19 % in 2004 ) , dividend payments made to non-corporates ( for example , individuals
, trusts and personal representatives of deceased persons ) would be subject to additional corporation tax , bringing the corporation tax paid up to 19 % . For
example , a company making £ 10,000 profit , and making a £ 6,000 dividend distribution to an individual and £ 4,000 to another company would pay 19 %
corporation tax on the £ 6,000 . Although this measure substantially reduced the number of small businesses incorporating , the Chancellor in the 2006 Budget
said tax avoidance by small businesses through incorporation was still a major issue , and scrapped the starting rate entirely . Historic tax revenues ( edit )
UK Corporation Tax Revenue 1999 to 2016 10,000 20,000 30,000 40,000 50,000 Taxable profits and accounting profits ( edit ) The starting point for computing
taxable profits is profits before tax ( except for a life assurance company ) .
</item 4>

<item 5>
United Kingdom corporation tax
United Kingdom corporation tax - wikipedia United Kingdom corporation tax Jump to : navigation , search Throughout this article , the unqualified term `` pound
'' and the £ symbol refer to the Pound sterling . UK Corporation Tax Receipts from 1999 - 2016 , both in absolute terms and as % of GDP . Taxation in the United
Kingdom UK Government Departments HM Treasury HM Revenue and Customs UK Government VAT Income tax National Insurance Corporation tax Capital gains tax Motoring
taxes Inheritance tax Stamp duty Insurance Premium Tax Air Passenger Duty PAYE Scottish Government Revenue Scotland Scottish income tax Land and Buildings
Transaction Tax Scottish Landfill Tax Air Departure Tax Welsh Government Welsh Revenue Authority Land Transaction Tax Landfill Disposals Tax Local Government
Council Tax Domestic rates in Northern Ireland Business rates in England Business rates in Wales Business rates in Scotland Business rates in Northern Ireland
In the United Kingdom , corporation tax is a corporate tax levied in the United Kingdom on the profits made by UK - resident companies and on the profits of
entities registered overseas with permanent establishments in the UK . Until 1 April 1965 , companies were taxed at the same income tax rates as individual
taxpayers , with an additional profits tax levied on companies .
</item 5>

<item 6>
United Kingdom corporation tax
The 2002 Budget cut the starting rate to zero , with marginal relief applying in the same way . This caused a significant increase in the number of companies
being incorporated , as businesses that had operated as self - employed , paying income tax on profits from just over £ 5,000 , were attracted to the
corporation tax rate of 0 % on income up to £ 10,000 . Previously self - employed individuals could now distribute profits as dividend payments rather than
salaries . For companies with profits under £ 50,000 the corporation tax rate varied between 0 % and 19 % . Because dividend payments come with a basic rate tax
credit , provided the recipient did not earn more than the basic rate allowance , no further tax would be paid . The number of new companies being formed in
2002 -- 2003 reached 325,900 , an increase of 45 % on 2001 -- 2002 . The fact that individuals operating in this manner could potentially pay no tax at all was
felt by the government to be unfair tax avoidance , and the 2004 Budget introduced a Non-Corporate Distribution Rate .
</item 6>

<item 7>
United Kingdom corporation tax
^ Jump up to : `` Finance Act 1965 ( c. 25 ) , from UK Statute Law Database '' . UK Statutory Publications Office , Ministry of Justice . Retrieved 9 May 2007 .
Jump up ^ Tax Law Rewrite Archived 18 April 2006 at the Wayback Machine. , Her Majesty 's Revenue and Customs ( HMRC ) . Retrieved 17 April 2007 Jump up ^ ( 1 )
Income and Corporation Taxes Act 1988 ( c. 1 ) , Office of Public Sector Information , responsible for the operation of Her Majesty 's Stationery Office ( HMSO
) , ISBN 0 - 10 - 540188 - 9 Jump up ^ Most income tax rules have been rewritten in the Income Tax ( Earnings and Pensions ) Act 2003 , Income Tax ( Trading and
Other Income ) Act 2005 , and Income Tax Act 2007 . ^ Jump up to : Rates of Corporation Tax ( PDF ) Archived 9 June 2007 at the Wayback Machine. , HMRC .
</item 7>

<item 8>
United Kingdom corporation tax
Corporate Tax rates for Financial Years 2008 -- 2014 2008 -- 2010 2011 2012 2013 2014 Small profits rate 21 % 20 % 20 % 20 % 20 % Small profits upper limit £
300,000 £ 300,000 £ 300,000 £ 300,000 £ 300,000 Marginal relief limits £ 300,001 -- £ 1,500,000 £ 300,001 -- £ 1,500,000 £ 300,001 -- £ 1,500,000 £ 300,001 -- £
1,500,000 £ 300,001 -- £ 1,500,000 Main rate 28 % 26 % 24 % 23 % 21 % Notes : The bands shown on the right hand side are divided by one plus the number of
associates ( usually the only associates a company has are fellow group companies , but the term is more widely defined ) The reduced rates do not apply to
close investment holding companies ( companies controlled by fewer than 5 people ( plus associates ) or by their directors / managers , whose main activity is
the holding of investments ) .
</item 8>

<item 9>
United Kingdom corporation tax
Relief for expenses ( edit ) Most direct expenses are deductible when calculating taxable income and chargeable gains . Notable exceptions include any costs of
entertaining clients . Companies with investment business may deduct certain indirect expenses known as `` expenses of management '' when calculating their
taxable profits . A similar relief is available for expenses of a life assurance company taxed on the I minus E basis which relate to the company 's basic life
assurance and general annuity business . Donations made to charities are also normally deducted in calculating taxable income if made under Gift Aid . Rates and
payment ( edit ) The 2007 Budget announced a main rate cut from 30 % to 28 % , effective from April 2008 . At the same time , the small companies ' rate was
increased from 19 % to 20 % from April 2007 , 21 % in April 2008 , to stop `` individuals artificially incorporating as small companies to avoid paying their
due share of tax , a practice if left unaddressed would cost the rest of the taxpaying population billions of pounds '' . The rate of corporation tax is
determined by the financial year , which runs from 1 April to the following 31 March .
</item 9>

<item 10>
United Kingdom corporation tax
, HMRC . Retrieved 13 April 2007 Jump up ^ `` Corporation Tax rates and reliefs - GOV.UK '' . www.gov.uk . Retrieved 2015 - 10 - 13 . ^ Jump up to :
Metallgesellschaft Ltd and Others , Hoechst AG , Hoechst UK Ltd and Commissioners of Inland Revenue , H.M. Attorney General ECJ Cases C - 397 / 98 and 410 / 98
( Joined cases ) , European Court of Justice , 2001 . Retrieved 9 May 2007 Jump up ^ `` Corporation Tax Statistics : Analyses of Corporation Tax receipts and
liabilities '' ( PDF ) . HM Revenue & Customs . 28 August 2015 . p. 8 . Archived from the original ( PDF ) on 4 March 2016 . ^ Jump up to : Corporate Tax ( PDF
) Jump up ^ Daunton , Martin ( 2002 ) . Just Taxes : The Politics of Taxation in Britain , 1914 -- 1979 ( pdf ) . Cambridge University Press .
</item 10>
=== END ITEM id=1278108785920fce ===

=== ITEM id=2badebdcac37a32e ===
Gold sentences and facts:
Sentence 0: Republic of Doyle is a Canadian comedy - drama television series set in St. John 's , Newfoundland and Labrador which aired on CBC Television from January 6 , 2010 to December 10 , 2014 .
  Fact 0.0: Republic of Doyle is a Canadian comedy-drama television series.
  Fact 0.1: Republic of Doyle is set in St. John's, Newfoundland and Labrador.
  Fact 0.2: Republic of Doyle aired on CBC Television.
  Fact 0.3: Republic of Doyle aired from January 6, 2010 to December 10, 2014.

Retrieved items:
<item 1>
Republic of Doyle
April 19 , 2012 . Retrieved April 19 , 2012 . ^ Jump up to : `` Celebrating the Can - combo of Republic of Doyle and Murdoch Mysteries '' Archived 2013 - 12 -
12 at Archive.is . National Post , November 25 , 2013 . ^ Jump up to : `` List of Republic of Doyle Episodes . '' Wikipedia . Wikimedia Foundation , 13 Feb.
2014 . Web . 17 Feb. 2014 . Jump up ^ `` List of Republic of Doyle episodes '' Wikipedia , Wikimedia Foundation Sunday June 21 , 2015 Jump up ^ `` Republic of
Doyle episode list '' IMDB Sunday June 21 , 2015 Jump up ^ Wild , Diane ( January 7 , 2010 ) . `` Ratings : Republic of Doyle , 18 to Life , Dragons ' Den ,
Heartland '' . TV Eh ? . Retrieved January 22 , 2010 . Jump up ^ Brioux , Bill ( January 13 , 2011 ) . `` Doyle & Dragons roar back on CBC '' . TV Feeds My
Family .
</item 1>

<item 2>
Republic of Doyle
Republic of Doyle - wikipedia Republic of Doyle Jump to : navigation , search Republic of Doyle Genre Comedy - drama Police procedural Created by Allan Hawco
Malcolm MacRury Perry Chafe Starring Allan Hawco Seán McGinley Lynda Boyd Krystin Pellerin Mark O'Brien Marthe Bernard Bob Cole Opening theme `` Oh Yeah '' by
Great Big Sea Original language ( s ) English No. of seasons 6 No. of episodes 77 ( list of episodes ) Production Executive producer ( s ) Allan Hawco , John
Vatcher , Michael Levine Location ( s ) St. John 's , Newfoundland and Labrador , Canada Cinematography Malcolm Cross Running time 44 minutes Production company
( s ) Take the Shot Productions Fireworks ( seasons 1 - 2 ) Content Film ( season 3 - 6 ) Distributor Trifecta Entertainment & Media ( United States ) Release
Original network CBC Television Picture format 1080i ( HDTV ) Original release January 6 , 2010 -- December 10 , 2014 External links Website Republic of Doyle
is a Canadian comedy - drama television series set in St.
</item 2>

<item 3>
Republic of Doyle
On September 6 , 2016 , eOne will release Republic of Doyle - The Complete Series on DVD in Canada . Acorn Media has released the first two seasons on DVD in
the USA . In Region 4 , Beyond Home Entertainment has released the first two seasons on DVD in Australia . DVD name Ep # Release dates Region 1 ( CAN ) Region 4
The Complete First Season 12 November 16 , 2010 May 4 , 2011 The Complete Second Season 13 July 19 , 2011 April 4 , 2012 The Complete Third Season 13 November
20 , 2012 TBA The Complete Fourth Season 13 October 1 , 2013 TBA The Complete Fifth Season 16 September 30 , 2014 TBA The Complete Sixth Season 10 April 21 ,
2015 TBA The Complete Series 77 September 6 ,
</item 3>

<item 4>
Republic of Doyle
Rose gets in trouble with the police for carrying a gun . Tinny is bothered by the quickly growing relationship between Des and Chandra , a university student
of medicine . Kathleen , a newly introduced character that serves as Jake 's sister , is helped with her mothering issues by Rose . The two begin to progress in
their friendship . Des finds himself in a precarious position -- choosing between Tinny and Chandra . He decides to break up with Chandra and pursue a romance
with Tinny . Kathleen faces parenting issues at home . Des attempts to impress Jake by helping him in an investigation using his various connections , while
Allison jeopardizes the safety of the Doyle household with a mistake from her past . Mal becomes tied up in complications with his former wife while Tinny
obsesses over her death and Kathleen experiences troubles in their relations as a result of a poor decision in Kathleen 's history . George , an unappreciated
individual in the Republic , bothers Kathleen by scamming her , but Jake comes to the rescue and saves her from his tricks . The season ends with Tinny
discovering the identity of her father , which is not revealed to the viewers .
</item 4>

<item 5>
Graph query row:
entity: Republic of Doyle
relationship: LOCATED_IN
related: St. John's
</item 5>

<item 6>
Republic of Doyle
Contents ( hide ) 1 Cast 1.1 Main 1.2 Recurring 2 Characters 3 Production 4 Season synopses 4.1 Season One 4.2 Season Two 4.3 Season Three 4.4 Season Four 4.5
Season Five 4.6 Season Six 5 Episodes 6 Reception 6.1 Ratings 7 Awards and nominations 7.1 Canadian Cinema Editors Awards 7.2 Canadian Comedy Awards 7.3
Canadian Screen Awards 7.4 Gemini Awards 8 DVD releases 9 International broadcasters 10 References 11 External links Cast ( edit ) Main ( edit ) Allan Hawco --
Jake Doyle ( Seasons 1 -- 6 ) Seán McGinley -- Malachy Doyle ( Seasons 1 -- 6 ) Lynda Boyd -- Rose Miller ( Seasons 1 -- 6 ) Krystin Pellerin -- Leslie Bennett
( Seasons 1 -- 6 ) Rachel Wilson -- Dr. Nikki Renholds ( Main , Season 1 ; Recurring , Seasons 2 -- 6 ) Mark O'Brien -- Desmond `` Des '' Courtney ( Seasons 1
-- 6 ) Marthe Bernard -- Katrina `` Tinny '' Doyle (
</item 6>

<item 7>
Republic of Doyle
Jump up ^ `` Republic of Doyle , Season 2 '' . Amazon.com . Retrieved 2017 - 10 - 04 . Jump up ^ `` REPUBLIC OF DOYLE - SEASON 1 Television Series Drama Comedy
'' . Beyondhomeentertainment.com.au . Retrieved 2012 - 11 - 09 . Jump up ^ `` REPUBLIC OF DOYLE - SEASON 2 Television Series Drama Comedy '' .
Beyondhomeentertainment.com.au . Retrieved 2012 - 11 - 09 . Jump up ^ `` Republic of Doyle '' . TVSA. 2010 - 08 - 01 . Retrieved 2010 - 08 - 01 . Jump up ^ ``
UKTV enters Republic of Doyle '' ( Press release ) . C21 Media . 2010 - 08 - 26 . Retrieved 2010 - 08 - 26 . Jump up ^ `` ABC2 Programming Airdate : Republic of
Doyle ( episode one ) '' . ABC Television Publicity. 2010 - 11 - 20 . Jump up ^ Newsome , Brad ( 6 January 2012 ) .
</item 7>

<item 8>
Republic of Doyle
Jump up ^ Newsome , Brad ( 6 January 2012 ) . `` Republic of Doyle , Friday , January 6 '' . The Sydney Morning Herald . Retrieved 17 January 2012 . Jump up ^
Daniel MacEachern ( 2013 - 04 - 17 ) . `` ' Republic of Doyle ' headed for U.S. '' The Telegram . Retrieved 2014 - 11 - 21 . External links ( edit ) Television
in Canada portal Official website Republic of Doyle on IMDb Retrieved from `` https://en.wikipedia.org/w/index.php?title=Republic_of_Doyle&oldid=837889899 ''
Categories : 2010 Canadian television series debuts CBC Television shows Culture of St.
</item 8>

<item 9>
Republic of Doyle
John 's , Newfoundland and Labrador Irish - Canadian culture Television shows set in Newfoundland and Labrador Television series produced in Newfoundland and
Labrador 2014 Canadian television series endings 2010s Canadian comedy - drama television series Television series by Entertainment One Fictional Canadian
people of Irish descent Hidden categories : Webarchive template archiveis links Talk Contents About Wikipedia Deutsch Français Polski Português Edit links This
page was last edited on 23 April 2018 , at 17 : 01 . About Wikipedia
</item 9>

<item 10>
Republic of Doyle
Dramatic Series Gordon Pinsent Won 2014 Best Cross-Platform Project , Fiction - The Republic of Doyle Ride - Along App Allen Martin , Eva Riinitze , Fergus
Heywood , Helen Asimakis , John Vatcher , Mike Evans , Rose Paton Nominated Gemini Awards ( edit ) Year Category Nominee Result Ref Best Dramatic Series Allan
Hawco , John Vatcher , Rob Blackie , Michael Levine Nominated Best Performance by an Actor in a Continuing Leading Dramatic Role Allan Hawco Nominated Best
Performance by an Actress in a Continuing Leading Dramatic Role Lynda Boyd Nominated Best Performance by an Actress in a Featured Supporting Role in a Dramatic
Series Rachel Wilson Nominated Best Photography in a Dramatic Program or Series Michael Storey Nominated 2011 Best Performance by an Actress in a Continuing
Leading Dramatic Role Krystin Pellerin Nominated Best Production Design or Art Direction in a Fiction Program or Series Gordon Barnes Nominated Best Sound in a
Dramatic Series Scott Yates , Peter Clements , Harvey Hyslop , Andrew Tay , Paul Steffler , Mark Shnuriwsky , Lori Clarke Nominated DVD releases ( edit )
Entertainment One has released all six seasons on DVD in Canada .
</item 10>

<item 11>
Republic of Doyle
2015 TBA The Complete Series 77 September 6 , 2016 TBA International broadcasters ( edit ) Country Channel Premiere date South Africa Fox Entertainment 1 August
2010 United Kingdom Alibi 27 October 2010 Australia ABC2 ( season one ) 13th Street ( season two -- ) 6 November 2010 Brazil Globosat HD 11 November 2010
Estonia Fox Crime 11 September 2010 Serbia Fox Crime 14 October 2010 Bulgaria Fox Crime 4 December 2010 Poland TVP2 25 December 2012 Germany 13th Street 16
October 2013 United States CW Every Saturday and Sunday Netherlands 13th Street Until Friday 13 March 2015 , daily Monday - Friday Republic of Doyle is aired in
the USA on various stations via syndication . References ( edit ) Jump up ^ `` CBC winter season brings 3 new shows '' . cbc.ca , November 25 , 2009 . Jump up ^
`` Full Cast & Crew . '' IMDb . IMDb.com , n.d. Web . 17 Feb. 2014 . Jump up ^ `` Republic of Doyle renewed for 6th season '' .
</item 11>

<item 12>
Republic of Doyle
Courtney ( Seasons 1 -- 6 ) Marthe Bernard -- Katrina `` Tinny '' Doyle ( Seasons 1 -- 6 ) Bob Cole -- Voice of the Republic ( Seasons 1 -- 6 ) Recurring ( edit
) Steve O'Connell -- Sergeant Daniel Hood ( Seasons 1 -- 6 ) Sean Panting -- Walter McLean ( Seasons 1 -- 6 ) Michelle Nolden -- Allison Jenkins ( Seasons 2 --
5 ) Jonathan Goad -- Christian Doyle ( Seasons 1 -- 6 ) Krista Bridges - Kathleen Doyle ( Seasons 3 - 6 ) Lola Tash -- Sloan Daniels ( appears in 12 episodes
from Seasons 5 -- 6 ) Rick Roberts -- Mayor William Cadigan Clarke ( Seasons 2 -- 5 ) Jonathan Keltz -- Grayson Mann ( Seasons 4 -- 5 ) Patricia Isaac -- Monica
Hayward ( Season 4 ) Nicholas Campbell -- Martin Poole ( Seasons 1 -- 5 ) Paul Gross -- Kevin Crocker ( Seasons 2 -- 5 ) Gordon Pinsent -- Maurice Becker (
Seasons 1 -- 4 ) Victor Garber -- Garrison Steele ( Seasons 1 -- 5 ) Alan Doyle -- Wolf Redmond ( Seasons 2 --
</item 12>

<item 13>
Republic of Doyle
Sloan gets into trouble and Jake must bail her out by making a deal with Vick Saul . Even though she was not cleared by her therapist after having a panic
attack on duty , Leslie lends a hand to the Doyle clan to try and clear Jake 's name before it is too late . When Leslie 's past disobedience on the force comes
to light , she must work harder than ever to save her job . Jake 's murder conviction comes front and center as the season comes to a final close with all the
Doyle family trying to clear his name . Episodes ( edit ) Main article : List of Republic of Doyle episodes Season Episodes Originally aired First aired Last
aired 12 January 6 , 2010 ( 2010 - 01 - 06 ) April 7 , 2010 ( 2010 - 04 - 07 ) 13 January 12 , 2011 ( 2011 - 01 - 12 ) April 6 , 2011 ( 2011 - 04 - 06 ) 13
January 11 , 2012 ( 2012 - 01 - 11 ) April 4 ,
</item 13>

<item 14>
Republic of Doyle
Jake realizes he has other problems too ; his mischievous older brother , Christian makes an unexpected visit to his house , greeting him in the kitchen . After
Christian offends Jake , their relationship swiftly intensifies . The last episode of the season shows the characters ' struggle to keep their republic strong
as their relationships fall apart . Season two ( edit ) Season Two begins with Rose , Mal 's partner , dealing with the consequences of his recent heart attack
. Meanwhile , Jake and Leslie take initiatives to move past the hiccups in their relationship and move on from one another . Tinny , Jake 's niece , embarks on
an investment in order to raise personal funds , meanwhile , Mal discovers a secret that Rose has kept from him ; her mother stole her engagement ring . Jake
learns what Leslie sees their relationship as . As the season progresses , so does Tinny 's income business along with the amount of friends she makes . Jake as
well as the viewers are introduced to Allison , the crown attorney . Meanwhile , Mal and Rose experience issues in their marriage but are quickly able to
recover and move forward .
</item 14>

<item 15>
Republic of Doyle
The character name is evocative of the character name , Bobby Crocker , and the actor who played him , Kevin Dobson , in the classic television series Kojak (
1973 -- 78 ) , starring Telly Savalas . Production ( edit ) The show is filmed in and around St. John 's , Newfoundland and Labrador . The show 's star , Allan
Hawco , is also executive producer / showrunner / co-creator and head writer of the show . Other producers include John Vatcher ( exec producer ) , Rob Blackie
, Perry Chafe ( co-creator and writer ) and Michael Levine . In 2013 , Republic of Doyle aired a fictional crossover with another CBC Television crime drama ,
Murdoch Mysteries . With the two shows set over 100 years apart , Hawco appeared on the November 25 , 2013 episode of Murdoch Mysteries as Jacob Doyle , a 19th
- century ancestor of Jake Doyle , while Yannick Bisson appeared on the January 29 , 2014 episode of Republic of Doyle as Detective Bill Murdoch , a 21st -
century descendant of his regular character Detective William Murdoch .
</item 15>

<item 16>
Republic of Doyle
Season four ( edit ) The season kicks off with relatives from Ireland paying the Doyles a visit a bringing some drama along with them . As in the previous
season , Tinny still tries to unravel hidden secrets about her dad and succeeds in doing so ; she discovers her mother , Kathleen conceived her with a current
prisoner , Kevin Crocker . Tinny attempts to associate with Crocker by revealing her true identity as his daughter . Jake tries to redefine his relationship
with Leslie by reintroducing her into his world , and by doing so , he is able to once again gain her trust , as well as her affection . However ; disaster
strikes and Jake searches for the missing Leslie , who disappeared as a result of working a precarious case . Jake soon comes to the rescue , and saves Leslie
from her kidnapper . Soon after the major incident , Leslie is hit by personal issues regarding family : her father dies . Meanwhile , Tinny 's relations with
Crocker grow and Jake is troubled by the fact that Tinny is spending so much time with the con . Jake takes another hit after being kidnapped as his kidnapper
nearly takes his life by burning him to death .
</item 16>

<item 17>
Republic of Doyle
John 's , Newfoundland and Labrador which aired on CBC Television from January 6 , 2010 to December 10 , 2014 . The show stars Allan Hawco as private
investigator and former police officer Jake Doyle and Seán McGinley as his father , retired police officer Malachy Doyle . They partner as private investigators
with Rose Doyle , Malachy 's second wife , played by Lynda Boyd , in St. John 's . Krystin Pellerin stars as Constable / Sergeant Leslie Bennett , with Mark
O'Brien as Desmond `` Des '' Courtney , who works with the Doyles , and Marthe Bernard as Katrina `` Tinny '' Doyle , Jake 's niece and Malachy 's granddaughter
. Their cases involve them in all sorts of dealings -- not all of them on the right side of the law . The show was renewed on April 4 , 2014 , for a sixth and
final season .
</item 17>

<item 18>
Republic of Doyle
Amazon.ca . Retrieved 2014 - 07 - 23 . Jump up ^ `` ' Season 5 ' DVDs Are Coming Soon to Canada '' . Tvshowsondvd.com. 2014 - 08 - 29 . Retrieved 2017 - 10 - 04
. Jump up ^ `` It 's the End of the Republic with ' Season 6 : The Final Season ' '' . Tvshowsondvd.com. 2015 - 02 - 19 . Retrieved 2017 - 10 - 04 . Jump up ^
`` Front Cover Art for ' The Complete Series ' 19 - DVD Set '' . Tvshowsondvd.com. 2016 - 02 - 17 . Retrieved 2017 - 10 - 04 . Jump up ^ `` Acorn to Deliver a
State - Side Release of Season 1 DVDs '' . Tvshowsondvd.com. 2014 - 04 - 21 . Retrieved 2014 - 07 - 23 . Jump up ^ `` Republic of Doyle , Season 2 '' .
Amazon.com .
</item 18>

<item 19>
Republic of Doyle
Season synopses ( edit ) Season one ( edit ) Premiering on January 6 , 2010 , the show introduces Allan Hawco as Jake Doyle and Sean McGinley as Mal Doyle as a
father and son pair of private investigators . The debut show also reveals relationship complications with Jake and his ex-wife Nikki and his new infatuation :
Leslie , the Inspector who works at the Royal Newfoundland Constabulary . While Jake tries to improve his relationship with Leslie , he discovers he may have
impregnated his ex-wife , but soon discovers the positive pregnancy test he found in her garbage can did not belong to her . After he realizes he is free from
the burden of having to deal with child - support , his relationship with Leslie develops as Nikki 's relationship with her new boyfriend grows . However ,
Leslie soon begins to decide whether her relationship with Jake will prove beneficial in the future . As Jake finalizes his divorce with Nikki , his
relationship status with Leslie improves to good friends . Yet Leslie 's focus quickly shifts to her new title as Sergeant after being promoted to the position
.
</item 19>

<item 20>
Republic of Doyle
2012 ( 2012 - 01 - 11 ) April 4 , 2012 ( 2012 - 04 - 04 ) 13 January 6 , 2013 ( 2013 - 01 - 06 ) April 21 , 2013 ( 2013 - 04 - 21 ) 5 16 October 2 , 2013 ( 2013
- 10 - 02 ) February 5 , 2014 ( 2014 - 02 - 05 ) 6 10 October 15 , 2014 ( 2014 - 10 - 15 ) December 10 , 2014 ( 2014 - 12 - 10 ) Reception ( edit ) Ratings (
edit ) Season Timeslot ( ET ) # Ep . Premiered Ended TV season Viewers Date Premiere viewers Date Finale viewers Wednesday 9 : 00pm 12 January 6 , 2010 969,000
April 7 , 2010 ? ? 13 January 12 , 2011 1,038,000 April 6 , 2011 ? 2011 ? 13 January 11 , 2012 ?
</item 20>
=== END ITEM id=2badebdcac37a32e ===

=== ITEM id=b4127f9dec3c6af8 ===
Gold sentences and facts:
Sentence 0: The Silent Historian (original title: "Het zwijgen van Loe de Jong [The Silence of Loe de Jong]") is a 2011 Dutch documentary film by Simonka de Jong, shown as part of the January 2012 New York Jewish Film Festival, presented in partnership with Jewish Museum and Film Society of Lincoln Center.
  Fact 0.0: The Silent Historian has the original title 'Het zwijgen van Loe de Jong [The Silence of Loe de Jong]'.
  Fact 0.1: The Silent Historian is a 2011 Dutch documentary film.
  Fact 0.2: The Silent Historian is a documentary film by Simonka de Jong.
  Fact 0.3: The Silent Historian was shown as part of the January 2012 New York Jewish Film Festival.
  Fact 0.4: The January 2012 New York Jewish Film Festival screening of The Silent Historian was presented in partnership with the Jewish Museum.
  Fact 0.5: The January 2012 New York Jewish Film Festival screening of The Silent Historian was presented in partnership with the Film Society of Lincoln Center.
Sentence 1: The Betrayal — Nerakhoon is a 2008 documentary film directed by Ellen Kuras and Thavisouk Phrasavath.
  Fact 1.0: The Betrayal — Nerakhoon is a 2008 documentary film.
  Fact 1.1: The Betrayal — Nerakhoon was directed by Ellen Kuras.
  Fact 1.2: The Betrayal — Nerakhoon was directed by Thavisouk Phrasavath.

Retrieved items:
<item 1>
Thérèse Raquin (1928 film)
Thérèse Raquin is a 1928 drama film directed by Jacques Feyder.

 It is the third silent film adaptation of the novel of the same name by Émile Zola.

 The film stars Gina Manès as Thérèse Raquin, Wolfgang Zilzer as Monsieur Raquin, and Jeanne Marie Laurent as Madame Raquin.

 The décors of the Paris suburbs for the film were built by André Andrejew.

 The film was produced by Deutsche Film Union in Germany, with German and French actors, in a French-German co-production, to be later released at the same time
in France as "Thérèse Raquin" and Germany as Du sollst nicht ehebrechen!

.

 As no words were spoken, both versions differed only with the language of intertitles.

 The British title at the time of the film's original release was Thou Shalt Not.

 This is last silent film imports distributed by Warner Bros.' newly acquired First National subsidiary.

 No dialong with music score and sound effects.
</item 1>

<item 2>
The Namesake (film)
The Namesake is a 2006 Indian-American drama film which was released in the United States on 9 March 2007, following screenings at film festivals in Toronto and
New York City.

 It was directed by Mira Nair and is based upon the novel of the same name by Jhumpa Lahiri, who appeared in the movie.

 Sooni Taraporevala wrote the screenplay.

 The film received positive reviews from American critics.

 The film stars Tabu, Irrfan Khan, Kal Penn and Sahira Nair.
</item 2>

<item 3>
Innocence (2013 film)
Innocence is a 2013 American horror drama film directed by Hilary Brougher, who co-wrote the film with Tristine Skyler.

 The movie is based on the 2000 novel of the same name by Jane Mendelsohn.

 It had its world premiere on 26 October, 2013 at the Austin Film Festival and received a limited theatrical release in the United States on 5 September, 2014.

 The movie stars Sophie Curtis, Kelly Reilly, Graham Phillips, Linus Roache, Sarah Sutherland and Stephanie March.
</item 3>

<item 4>
Kathryn Bigelow
Kathryn Ann Bigelow ( ; born November 27, 1951) is an American director, producer, and writer.

 Her films include the vampire Western horror film "Near Dark" (1987), the action crime film "Point Break" (1991), the science fiction action thriller "Strange
Days" (1995), the mystery thriller "The Weight of Water" (2000), the submarine thriller "" (2002), the war film "The Hurt Locker" (2008), the action thriller
war film "Zero Dark Thirty" (2012), the short film "Last Days" (2014), and the period crime drama "Detroit" (2017).

 "The Hurt Locker" won the 2009 Academy Award for Best Picture and the BAFTA Award for Best Film, and was nominated for the 2010 Golden Globe Award for Best
Drama.

 She has also acted as producer and writer for many of her films.
</item 4>

<item 5>
The Swindlers (2017 film)
The Swindlers is an upcoming South Korean crime drama film directed by Jang Chang-won.

 The film stars Hyun Bin, Yoo Ji-tae, Bae Seong-woo, Park Sung-woong, Nana and Ahn Se-ha.
</item 5>

<item 6>
The Decembrists (film)
The Decembrists (Russian: Декабристы , "Dekabristy " ) is a 1927 Soviet silent historical drama film directed by Aleksandr Ivanovsky.
</item 6>

<item 7>
Faraz Anwar (film)
Faraz Anwar – Documentary is a 2005 documentary film directed and produced by Haroon Sheikh.

 The documentary film follows the experience of Faraz Anwar, lead guitarist and vocalist of the Pakistani progressive rock band Mizraab, in the music industry.

 The documentary was released on November, 2005, by Poison Wood Productions.
</item 7>

<item 8>
First Kill
First Kill is a 2001 Dutch documentary film that revolves around the psychology of war.

 Important turning points in the Vietnam War are used to illustrate the effect of war on body and mind.

 The documentary consists of interviews with Michael Herr and several Vietnam veterans.

 The depth of the interviews provides insight into the feelings that accompany violence, fear, hate, seduction and pleasure.
</item 8>

<item 9>
The Betrayal – Nerakhoon
The Betrayal — Nerakhoon is a 2008 documentary film directed by Ellen Kuras and Thavisouk Phrasavath.
</item 9>

<item 10>
Illusions &amp; Mirrors
Illusions & Mirrors is a 2013 short film directed by Iranian-born American artist and filmmaker Shirin Neshat.

 The film, shot in black-and-white, stars Tarek Aylouch, Michael Markiewicz, and the Israeli-born American actress Natalie Portman.

 The film was commissioned by Dior, for which Portman is a spokesmodel, for the Miss Dior Expo at the Grand Palais, Paris.

 Shirin Neshat said that the film is a tribute to the black-and-white silent films made by such surrealist filmmakers as Man Ray, Jean Cocteau, Luis Buñuel, and
Maya Deren.
</item 10>

<item 11>
Sathish Kalathil
Sathish Kalathil (മലയാളം: ) is an Indian film and documentary Director and Producer in malayalam.

 He is also Story Writer, and Lyricist.

 His experimental works are well known and appropriately discussed in Malayalam Cinema industry and his debut movie Jalachhayam (2010) was well discussed
according to its experimental approach.

 Actually, his first venture was in 2008 named Veena Vaadanam, a documentary film about Art (Painting) and that was his first experimental entry in movie.

 In 2012, he directed Laloorinu Parayanullathu, a social committed documentary film about Municipal solid waste.
</item 11>

<item 12>
The Price of Betrayal
The Price of Betrayal (Swedish: "Judaspengar" ) is a 1915 Swedish silent drama film directed by Victor Sjöström.
</item 12>

<item 13>
The Silent Historian
The Silent Historian (original title: "Het zwijgen van Loe de Jong [The Silence of Loe de Jong]") is a 2011 Dutch documentary film by Simonka de Jong, shown as
part of the January 2012 New York Jewish Film Festival, presented in partnership with Jewish Museum and Film Society of Lincoln Center.
</item 13>

<item 14>
Unchained Memories
Unchained Memories is a 2003 documentary film about the stories of former slaves interviewed during the 1930s as part of the Federal Writers' Project and
preserved in the WPA Slave Narrative Collection.

 This HBO film interpretation directed by Ed Bell and Thomas Lennon is a compilation of slave narratives, narrated by actors, emulating the original
conversation with the interviewer.

 The slave narratives may be the most accurate in terms of the everyday activities of the enslaved, serving as personal memoirs of more than two thousand former
slaves.

 The documentary depicts the emotions of the slaves and what they endured.

 The "Master" had the opportunity to sell, trade, or kill the enslaved, for retribution should one slave not obey.
</item 14>

<item 15>
Deep Trap
Deep Trap () (previously known as Exchange) is a 2015 South Korean crime thriller film starring Ma Dong-seok, Jo Han-sun and Kim Min-kyung, and directed by Kwon
Hyung-jin.

 Based on an actual SNS crime, it depicts the terror experienced by a married couple while on a trip to an isolated island.

 It won Best Film Award in the Orient Express section at the Fantasporto in 2016.
</item 15>

<item 16>
Neethu
Neethu (born 2 September 1986) is an Indian film actress, who predominantly appears in Kannada-language films and few Tulu and Malayalam films.

 Her commercial successful movies include Joke Falls (2004), Beru (2005), Photographer (2006) - Malayalam debut, Koti Chennaya (2007), Gaalipata (2008)- (her
biggest commercial success up to date.)

, Krishna Nee Late Aagi Baaro (2009) and many others.

 She has done cameos in other successful movies like Abhinetri (2015 film) and Fair & Lovely.

 Her career include working with actors like Ramesh Aravind, V. Ravichandran, Mohanlal, H. G. Dattatreya, Kishore Kumar G, Ganesh, Jaggesh, Doddanna, Anant Nag,
Vijay Raghavendra, Ravishankar Gowda, Dileep Raj, Rajesh Krishnan, Shivadhwaj shetty, Diganth, Mohan Shankar, Naveen Krishna.
</item 16>

<item 17>
Betrayal (1929 film)
Betrayal was a 1929 drama film produced for Famous Players-Lasky and released by Paramount Pictures.

 The film is the last silent film directed by Lewis Milestone, the last silent performance by Gary Cooper, the last silent performance by Germany's Emil
Jannings, and the only onscreen pairing of Cooper and Jannings.

 It is considered a lost film.
</item 17>

<item 18>
The Counterfeiters (2007 film)
The Counterfeiters (German: "Die Fälscher" ) is a 2007 Austrian-German drama film written and directed by Stefan Ruzowitzky.

 It fictionalizes Operation Bernhard, a secret plan by Nazi Germany during World War II to destabilize the United Kingdom by flooding its economy with forged
Bank of England pound notes.

 The film centres on a Jewish counterfeiter, Salomon 'Sally' Sorowitsch, who is coerced into assisting the operation at the Sachsenhausen concentration camp.
</item 18>

<item 19>
The Deal (2015 film)
The Deal (; lit.

 "Murder Request") is a 2015 South Korean crime thriller film directed by Son Yong-ho.
</item 19>

<item 20>
No Names on the Doors
No Names on the Doors (Hebrew: אין שמות על הדלתות‎ ) is a 1997 Israeli drama directed by Nadav Levitan.

 The film was screened at the Berlin International Film Festival, the Montpellier Film Festival, the Shanghai International Film Festival, and the Melbourne
International Film Festival.

 It received two nominations for an Ophir Award in the categories of Best Actor and Best Screenplay.
</item 20>
=== END ITEM id=b4127f9dec3c6af8 ===
