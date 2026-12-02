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

=== ITEM id=72838c7de97b5eb4 ===
Gold sentences and facts:
Sentence 0: Hydrangea ( ; common names hydrangea or hortensia) is a genus of 70–75 species of flowering plants native to southern and eastern Asia (China, Japan, Korea, the Himalayas, and Indonesia) and the Americas.
  Fact 0.0: Hydrangea is a genus of flowering plants.
  Fact 0.1: Hydrangea's common names are hydrangea or hortensia.
  Fact 0.2: The Hydrangea genus has 70 to 75 species.
  Fact 0.3: Hydrangea plants are native to southern and eastern Asia.
  Fact 0.4: Hydrangea plants are native to China, Japan, Korea, the Himalayas, and Indonesia.
  Fact 0.5: Hydrangea plants are native to the Americas.
Sentence 1:  It contains, 13–18 species, but is best known for a single species, Jequirity ("A. precatorius").
  Fact 1.0: The subject of this sentence contains 13 to 18 species.
  Fact 1.1: The subject of this sentence is best known for a single species.
  Fact 1.2: That single species is Jequirity.
  Fact 1.3: Jequirity is also called A. precatorius.

Retrieved items:
<item 1>
Hydrangea quercifolia
Hydrangea quercifolia, commonly known by its translation oakleaf hydrangea or oak-leaved hydrangea, is a species of flowering plant native to the Southeastern
United States, in woodland habitats from North Carolina west to Tennessee, and south to Florida and Louisiana.

 A deciduous shrub with white showy flower heads, it is a commonly grown garden plant.

 Numerous cultivars are available commercially.
</item 1>

<item 2>
Hydrangea arborescens
Hydrangea arborescens, commonly known as smooth hydrangea, wild hydrangea, or sevenbark, is a species of flowering plant in the family Hydrangeaceae.

 It is a small- to medium-sized, deciduous shrub up to 3 m tall that is native to the eastern United States.
</item 2>

<item 3>
Agastache urticifolia
Agastache urticifolia is a species of flowering plant in the mint family known by the common name nettleleaf giant hyssop or horse mint.

 It is native to western North America from British Columbia to California to Colorado, where it grows in many habitat types.

 This is an aromatic perennial herb growing an erect stem with widely spaced leaves, each lance-shaped to nearly triangular and toothed.

 The leaves are up to 8 centimeters long and 7 wide.

 The inflorescence is a dense spike of many flowers.

 Each flower has long sepals tipped with bright purple and tubular corollas in shades of pink and purple.

 The fruit is a light brown, fuzzy nutlet about 2 millimeters long.

 The plant was used medicinally by several Native American groups, especially the leaves.
</item 3>

<item 4>
Broussaisia
Broussaisia arguta, the kanawao, is a species of perennial flowering plant in the "Hydrangea" family, Hydrangeaceae, that is endemic to Hawaiʻ i.

 It is the only species in the monotypic genus Broussaisia.
</item 4>

<item 5>
Hemigraphis
Hemigraphis is a genus of plants in the family Acanthaceae, consisting of about 30 species native to tropical Asia.

 "Hemigraphis" is sometimes included in the genus "Strobilanthes"
</item 5>

<item 6>
Strobilanthes
Strobilanthes is a genus of about 350 species of flowering plants in the family Acanthaceae, mostly native to tropical Asia and Madagascar, but with a few
species extending north into temperate regions of Asia.

 Many species are cultivated for their 2-lipped, hooded flowers in shades of blue, pink, white and purple.

 Most are frost-tender and require protection in frost-prone areas.
</item 6>

<item 7>
Yucca
Yucca is a genus of perennial shrubs and trees in the family Asparagaceae, subfamily Agavoideae.

 Its 40-50 species are notable for their rosettes of evergreen, tough, sword-shaped leaves and large terminal panicles of white or whitish flowers.

 They are native to the hot and dry (arid) parts of the Americas and the Caribbean.

 Early reports of the species were confused with the cassava ("Manihot esculenta").

 Consequently, Linnaeus mistakenly derived the generic name from the Taíno word for the latter, "yuca" (spelled with a single "c").

 It is commonly found growing in rural graveyards and when in bloom the cluster of (usually pale) flowers on a thin stalk appear as floating apparitions.
</item 7>

<item 8>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 8>

<item 9>
Alismataceae
The water-plantains (Alismataceae) are a family of flowering plants, comprising 11 genera and between 85 and 95 species.

 The family has a cosmopolitan distribution, with the greatest number of species in temperate regions of the Northern Hemisphere.

 Most of the species are herbaceous aquatic plants growing in marshes and ponds.
</item 9>

<item 10>
Abrus canescens
Abrus canescens is a species of flowering plant belonging to the legume family, native to Africa.

 It is considered almost extinct.
</item 10>

<item 11>
Arnebia
Arnebia is a genus of flowering plants in the family Boraginaceae.
</item 11>

<item 12>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 12>

<item 13>
Hydrangea macrophylla
Hydrangea macrophylla is a species of flowering plant in the family Hydrangeaceae, native to Japan.

 It is a deciduous shrub growing to 2 m tall by 2.5 m broad with large heads of pink or blue flowers in summer and autumn.

 Common names include bigleaf hydrangea, French hydrangea, lacecap hydrangea, mophead hydrangea, penny mac and hortensia.

 It is widely cultivated in many parts of the world in many climates.

 It is not to be confused with "H. aspera" 'Macrophylla'.
</item 13>

<item 14>
Hydrangea heteromalla
Hydrangea heteromalla is a species of "Hydrangea" flower, native to the Himalayas and China.

 Average height is 10'-15' with inflorescences that are 5"-8" across and bloom May-June,full flowering only occurs in full sun.Is a very adaptable plant that is
hardy to USDA zones (4)5-7.

 This plant is seldom seen in American gardens although there is nice specimen at the Hillier Arboretum.
</item 14>

<item 15>
Hydrangea serrata
Hydrangea serrata is a species of flowering plant in the family Hydrangeaceae, native to mountainous regions of Korea and Japan.

 Common names include mountain hydrangea and tea of heaven.

 Growing to 1.2 m tall and broad, it is a deciduous shrub with oval leaves and panicles of blue and pink flowers in summer and autumn (fall).

 It is widely cultivated as an attractive ornamental shrub throughout the world in areas with suitable climate and soil.
</item 15>

<item 16>
Ericaceae
The Ericaceae are a family of flowering plants, commonly known as the heath or heather family, found most commonly in acid and infertile growing conditions.

 The family is large, with c. 4250 known species spread across 124 genera, making it the 14th most species-rich family of flowering plants.

 The many well-known and economically important members of the Ericaceae include the cranberry, blueberry, huckleberry, rhododendron (including azaleas), and
various common heaths and heathers ("Erica", "Cassiope", "Daboecia", and "Calluna" for example).
</item 16>

<item 17>
Hydrangea
Hydrangea ( ; common names hydrangea or hortensia) is a genus of 70–75 species of flowering plants native to southern and eastern Asia (China, Japan, Korea, the
Himalayas, and Indonesia) and the Americas.

 By far the greatest species diversity is in eastern Asia, notably China, Japan, and Korea.

 Most are shrubs 1 to 3 meters tall, but some are small trees, and others lianas reaching up to 30 m by climbing up trees.

 They can be either deciduous or evergreen, though the widely cultivated temperate species are all deciduous.
</item 17>

<item 18>
Abrus
Abrus is a genus of flowering plants in the pea family, Fabaceae and the only genus found in the tribe Abreae.

 It contains, 13–18 species, but is best known for a single species, Jequirity ("A. precatorius").

 The highly toxic seeds of that species are used to make jewellery.
</item 18>

<item 19>
Huernia
The genus Huernia (family Apocynaceae, subfamily Asclepiadoideae) consists of stem succulents from Eastern and Southern Africa, first described as a genus in
1810.

 The flowers are five-lobed, usually somewhat more funnel- or bell-shaped than in the closely related genus "Stapelia", and often striped vividly in contrasting
colours or tones, some glossy, others matt and wrinkled depending on the species concerned.

 To pollinate, the flowers attract flies by emitting a scent similar to that of carrion.

 The genus is considered close to the genera "Stapelia" and "Hoodia".

 The name is in honour of Justin Heurnius (1587–1652) a Dutch missionary who is reputed to have been the first collector of South African Cape plants.

 His name was actually mis-spelt by the collector.
</item 19>

<item 20>
Hydrangea paniculata
Hydrangea paniculata, the panicled hydrangea, is a species of flowering plant in the family Hydrangeaceae native to southern and eastern China, Korea, Japan and
Russia (Sakhalin).

 It was first formally described by Philipp Franz von Siebold in 1829.

 It is a deciduous shrub or small tree, 1 - tall by 2.5 m broad, growing in sparse forests or thickets in valleys or on mountain slopes.
</item 20>
=== END ITEM id=72838c7de97b5eb4 ===

=== ITEM id=f225ffde67fc92ab ===
Gold sentences and facts:
Sentence 0: Cantarella was a poison allegedly used by the Borgias during the papacy of Pope Alexander VI.
  Fact 0.0: Cantarella was a poison
  Fact 0.1: Cantarella was allegedly used by the Borgias
  Fact 0.2: The alleged use of Cantarella by the Borgias occurred during the papacy of Pope Alexander VI
Sentence 1:  The use of this poison is not well documented in any of the papal records and it was most likely conceived after 1503 as part of Pope Julius II's effort to remove his name from the records.
  Fact 1.0: The use of Cantarella is not well documented in any of the papal records
  Fact 1.1: Cantarella was most likely conceived after 1503
  Fact 1.2: Cantarella was most likely conceived as part of Pope Julius II's effort to remove his name from the records
Sentence 2: Damnatio memoriae is a modern Latin phrase literally meaning "condemnation of memory", meaning that a person must not be remembered.
  Fact 2.0: Damnatio memoriae is a modern Latin phrase
  Fact 2.1: Damnatio memoriae literally means condemnation of memory
  Fact 2.2: Damnatio memoriae means that a person must not be remembered

Retrieved items:
<item 1>
Dictatus papae
Dictatus papae is a compilation of 27 statements of powers arrogated to the Pope that was included in Pope Gregory VII's register under the year 1075.

 Some historians argue that it was written (or dictated) by Gregory VII himself; others argue that it has been inserted in the register at a later date, and
that it had a different origin.

 In 1087 Cardinal Deusdedit published a collection of decretals, dedicated to Pope Victor III, that embodied the law of the Church – Canon law – which he had
compiled from many sources, both legitimate and false (see Pseudo-Isidore).

 The "Dictatus papae" agrees so clearly and closely with this collection that some have argued the "Dictatus" must have been based on it; and so must be of a
later date of compilation and insertion in the papal register than 1087.
</item 1>

<item 2>
Lucrezia Borgia (play)
Lucrezia Borgia (French: "Lucrèce Borgia" ) is an 1833 play by the French writer Victor Hugo.

 It is a historical work portraying the Renaissance-era Italian aristocrat Lucrezia Borgia.

 The play (along with "Angelo, Tyrant of Padua") is believed to have been a major influence on Oscar Wilde's "The Duchess of Padua" (1891).
</item 2>

<item 3>
Dum Diversas
Dum Diversas (English: "Until different") is a papal bull issued on 18 June 1452 by Pope Nicholas V.

 It authorized Afonso V of Portugal to conquer Saracens and pagans and consign them to "perpetual servitude".

 Pope Calixtus III reiterated the bull in 1456 with "Inter Caetera" (not to be confused with Alexander VI's), renewed by Pope Sixtus IV in 1481 and Pope Leo X
in 1514 with "Precelse denotionis".

 The concept of the consignment of exclusive spheres of influence to certain nation states was extended to the Americas in 1493 by Pope Alexander VI with "Inter
caetera".
</item 3>

<item 4>
Portrait of Pope Julius II
Portrait of Pope Julius II is an oil painting of 1511–12 by the Italian High Renaissance painter Raphael.

 The portrait of Pope Julius II was unusual for its time and would carry a long influence on papal portraiture.

 From early in its life, it was specially hung at the pillars of the church of Santa Maria del Popolo, on the main route from the north into Rome, on feast and
high holy days.

 Giorgio Vasari, writing long after Julius' death, said that "it was so lifelike and true it frightened everyone who saw it, as if it were the living man
himself".
</item 4>

<item 5>
Giovanni Borgia (Infans Romanus)
Giovanni Borgia (March 1498 – 1548), known as the Infans Romanus ("the Roman child"), was born into the House of Borgia in secret and is of unclear parentage.

 Speculations of the child's parentage involve either Lucrezia Borgia with her alleged lover, Perotto Calderon or Cesare Borgia, or Pope Alexander VI as his
father.

 Cesare Borgia's biographer Rafael Sabatini says that the truth is fairly clear: Alexander fathered the child with an unknown Roman woman.
</item 5>

<item 6>
Pope Julius II
Pope Julius II (Italian: "Papa Giulio II" ; Latin: "Iulius II" ) (5 December 1443 – 21 February 1513), born Giuliano della Rovere, and nicknamed "The Fearsome
Pope" and "The Warrior Pope", was Pope from 1 November 1503 to his death in 1513.

 His papacy was marked by an active foreign policy, ambitious building projects, and patronage of the arts—he commissioned the destruction and rebuilding of St.
Peter's Basilica, and Michelangelo's decoration of the ceiling of the Sistine Chapel.

 In addition to an active military policy, he personally led troops into battle on at least two occasions, the first to expel Giovanni Bentivoglio from Bologna
(17 August 1506–23 March 1507), and the second in an attempt to recover Ferrara for the Papal States (1 September 1510–29 June 1512).
</item 6>

<item 7>
Battle of Cingoli
The Battle of Cingoli was fought in 1250 between the forces of the Holy Roman Empire and the armies of the Guelphs and the Papal States, the area being so
notable due to its nickname as "The Balcony of Marche".

 The Imperial forces inflicted a crushing defeat on the Pope's factions.

 After the battle, Frederick II, Holy Roman Emperor was smitten with leprosy, and Pope Innocent IV declared the illness to be an act of God.

 This was most probably due to the Emperor's excommunication; a common threat and practice for subduing overconfident Catholic leadership.
</item 7>

<item 8>
The Agony and the Ecstasy (film)
The Agony and the Ecstasy is a 1965 American film directed by Carol Reed, starring Charlton Heston as Michelangelo and Rex Harrison as Pope Julius II.

 The film was partly based on Irving Stone's biographical novel of the same name.

 This film deals with the conflicts of Michelangelo and Pope Julius II during the painting of the Sistine Chapel's ceiling.

 It also features a soundtrack co-written by prolific composers Alex North and Jerry Goldsmith.
</item 8>

<item 9>
Cantarella
Cantarella was a poison allegedly used by the Borgias during the papacy of Pope Alexander VI.

 It was probably a variation of arsenic or cantharidin powder (made from blister beetles) .

 The use of this poison is not well documented in any of the papal records and it was most likely conceived after 1503 as part of Pope Julius II's effort to
remove his name from the records.
</item 9>

<item 10>
Felice della Rovere
Felice della Rovere (c. 1483 – September 27, 1536), also known as Madonna Felice, was the illegitimate daughter of Pope Julius II.

 One of the most powerful women of the Italian Renaissance, she was born in Rome around 1483 to Lucrezia Normanni and Cardinal Giuliano della Rovere, later Pope
Julius II.

 Felice was well educated, became accepted into close courtly circles of aristocratic families, and formed friendships with scholars and poets through her
education and genuine interest in humanism.

 Through the influence of her father, including an arranged marriage to Gian Giordano Orsini, she wielded extraordinary wealth and influence both within and
beyond the Roman Curia.

 In particular, she negotiated a peace between Julius II and the Queen of France, and held the position of Orsini Signora for over a decade following the death
of her husband in 1517.

 Felice further increased her power through a castle that she bought with money received from her father, the Castle at Palo, and through her involvement in the
grain trade.
</item 10>

<item 11>
Sicut Dudum
Sicut Dudum (English: "Just As Long Ago" ) is a papal bull promulgated by Pope Eugene IV in Florence on January 13, 1435, which forbade the enslavement of local
natives in the Canary Islands who had converted or were converting to Christianity.

 "Sicut Dudum" was meant to reinforce "Creator Omnium", issued the previous year, condemning Portuguese slave raids in the Canary Islands.

 Over forty years after "Creator Omnium" and "Sicut Dudum, Pope Sixtus IV found it necessary repeat the prohibition in his papal bull "Regimini Gregis" which
threatened the excommunication of all captains or pirates who enslaved Christians.
</item 11>

<item 12>
Damnatio memoriae
Damnatio memoriae is a modern Latin phrase literally meaning "condemnation of memory", meaning that a person must not be remembered.
</item 12>

<item 13>
Pedro Luis de Borja Lanzol de Romaní
Pedro Luis de Borja Lanzol de Romaní, O.S.Io.Hieros.

 (1472–1511) was a Roman Catholic cardinal and cardinal-nephew and papal military leader.

 He received a wide variety of sinecures during the papacy of his great-uncle, Pope Alexander VI, but was exiled to Naples on the election of Borja rival Pope
Julius II.

 Borja also fought with the Knights Hospitaller in Jerusalem and Rhodes.
</item 13>

<item 14>
Papal conclave, September 1503
The papal conclave of September 1503 elected Pope Pius III to succeed Pope Alexander VI.

 Due to the Italian Wars, the College of Cardinals was surrounded by three potentially hostile armies, loyal to Louis XII of France, Ferdinand II of Aragon, and
Cesare Borgia (the cardinal-nephew of Alexander VI).
</item 14>

<item 15>
Dionigi di Borgo San Sepolcro
Dionigi joined the Order of Hermits at the Augustinian monastery in Borgo San Sepolcro at an early age.

 The convent had been founded in 1281 and was located in the valley of Spoleto.

 He was sent to study theology at the Sorbonne in Paris and graduated "baccalaureus sententiarius" during the academic year 1317-18.

 About 1324 he obtained a doctorate in theology and was a professor at Borgo San Sorbonne through 1328.

 While in Paris, he practised astrology, and predicted the unexpected death of Castruccio Castracani.

 Giovanni Villani wrote him with the latest news from Italy, deeply concerned about what Castracani and Emperor Louis the Bavarian were about to do; Dionigi
wrote back, saying that none of those things would happen, because Castracani was about to die — and he did.
</item 15>

<item 16>
Pier Luigi de Borgia, 1st duke of Gandía
Pier Luigi de Borgia, 1st duke of Gandía (Spanish: "Pedro Luis de Borja" , Latin: "Petrus Ludovicus de Boria" ) (1458 or 1460–1488 or 1491) was a Valencian
noble.

 Pier Luigi was the son of Cardinal Rodrigo Borgia (later Pope Alexander VI), and half-brother of Cesare Borgia, Gioffre Borgia, Giovanni Borgia and Lucrezia
Borgia.
</item 16>

<item 17>
Treaty of Ceprano (1230)
The Treaty of Ceprano was signed in Ceprano on August 1230 between Pope Gregory IX and Holy Roman Emperor Frederick II.

 Based on the terms of the accord, Frederick agreed not to violate any territories held by the Papacy.

 In return for Frederick's concessions in Sicily, the Pope removed his sentence of excommunication.

 Overall, the treaty helped to establish lines of reconciliation between the Holy Roman Empire and the Roman Catholic Church.
</item 17>

<item 18>
Truth prevails
The Latin version "Veritas vincit" was in use on the presidential banner from 1990 to 1992 as a linguistically neutral compromise reached between the Czech and
Slovak political representation.
</item 18>

<item 19>
Trial of Trebonius
The Trial of Trebonius refers to the military trial of the Roman soldier Trebonius for the killing of Gaius Lusius, his superior officer and nephew of the Roman
General and Consul Gaius Marius.

 The trial serves to show Marius’ impartiality when dealing out justice that made him popular among his soldiers as well as the common Roman citizen.

 Valerius Maximus calls Trebonius Gaius Plotius.

 Because Plutarch says that this even contributed to Marius' third election as consul, this most likely takes place in 104 BC.

 This event does not refer to Gaius Trebonius, one of the allies and later assassins of Julius Caesar.
</item 19>

<item 20>
Papal election, 1241
The papal election, following the death of Pope Gregory IX, from September 21 to October 25, 1241 elected Cardinal Goffredo da Castiglione as Pope Celestine IV.

 The election took place during the first of many protracted "sede vacantes" of the Middle Ages, and like many of them was characterized by disputes between
popes and the Holy Roman Emperor.

 Specifically, the election took place during the war between Frederick II, Holy Roman Emperor against the Lombard League and the deceased pontiff, Pope Gregory
IX, with Italy divided between pro-Papal and pro-Imperial factions known as the Guelphs and Ghibellines.
</item 20>
=== END ITEM id=f225ffde67fc92ab ===

=== ITEM id=de0b06f8d01373ea ===
Gold sentences and facts:
Sentence 0: Although Surface Pro 4 is backward compatible with Type Cover accessory of Surface Pro 3 , an attachable keyboard which doubles as a screen protector , the Surface Pro 4 Type Cover has been announced with and without a fingerprint ID sensor . The new Type Cover is thinner and lighter than its predecessor , has improved magnetic stability for lap use , a mechanical keyboard with improved key spacing , as well as a larger touchpad .
  Fact 0.0: Surface Pro 4 is backward compatible with the Type Cover accessory of Surface Pro 3.
  Fact 0.1: The Type Cover is an attachable keyboard that doubles as a screen protector.
  Fact 0.2: The Surface Pro 4 Type Cover has been announced with a fingerprint ID sensor.
  Fact 0.3: The Surface Pro 4 Type Cover has been announced without a fingerprint ID sensor.
  Fact 0.4: The new Type Cover is thinner than its predecessor.
  Fact 0.5: The new Type Cover is lighter than its predecessor.
  Fact 0.6: The new Type Cover has improved magnetic stability for lap use.
  Fact 0.7: The new Type Cover has a mechanical keyboard with improved key spacing.
  Fact 0.8: The new Type Cover has a larger touchpad.

Retrieved items:
<item 1>
Surface Pro 4
The common traits , inherited from the previous generation device , are a continuous kickstand , magnesium casing with a silver - colored back side , 802.11 a /
b / g / n / ac Wi - Fi radio , Bluetooth 4.0 Low Energy , full - size USB 3.0 port , microSD card reader , headset jack , Mini DisplayPort , Cover Port , and a
renamed SurfaceConnect , a port on the side to connect a wall charger , Docking Station or Surface Dock accessories .
</item 1>

<item 2>
Surface Pro 4
com LinkedIn LinkExchange Lionhead Studios Maluuba Massive Incorporated Mobile Data Labs Mojang Nokia Devices and Services Onfolio Pando Networks Perceptive
Pixel PlaceWare Powerset ProClarity Rare Revolution Analytics ScreenTonic Secure Islands Simplygon Skype Sunrise Atelier SwiftKey Winternals Software Teleo
Telekinesys Research Tellme Networks Twisted Pixel Games Vermeer Technologies Visio Corporation Vivaty VoloMetrix VXtreme WebTV Networks Xamarin Yammer Yupi
Portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Surface_Pro_4&oldid=823914317 '' Categories : Microsoft Surface Tablet computers introduced
in 2015 2 - in - 1 PCs Talk Contents About Wikipedia فارسی 한국어 Türkçe 中文 Edit links This page was last edited on 4 February 2018 , at 05 : 05 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 2>

<item 3>
Surface Pro 4
designed , developed , marketed , and produced by Microsoft . The Surface Pro 4 was announced on October 6 , 2015 alongside the Surface Book . In the U.S. and
Canada , the Surface Pro 4 was released on October 26 , 2015 . The Surface Pro 4 is an update over its predecessor , featuring Skylake CPUs , more RAM and SSD
options and a 12.3 - inch display with a greater resolution . At the same time , the device is compatible with most of its predecessor 's accessories . Contents
( hide ) 1 History 2 Features 2.1 Hardware 2.2 Software 2.3 Accessories 3 Issues 4 Reception 5 Timeline 6 References History ( edit ) The Surface Pro 4 was
announced on October 6 , 2015 alongside the Surface Book . Both devices were available for pre-order the following day and available for customers beginning on
October 26 , 2015 . The device initially exhibited failure to sleep properly , which drained the battery very quickly . Microsoft subsequently developed a fix
that was made available on February 17 , 2016 .
</item 3>

<item 4>
Surface Pro 4
With Windows 10 the Tablet mode is available when the Type Cover is detached from the device . In this mode , all windows are opened full - screen and the
interface becomes more touch - centric . The device also has a Windows Hello - compatible camera . It combines the use of a regular and infrared cameras to
authenticate the user . Accessories ( edit ) The Surface Pro 4 is backward compatible with all accessories of its predecessor . At the Windows 10 Devices Event
on 6 October , 2015 , alongside new Surface 2 - in - 1s , new accessories were announced . The Surface Dock is a redesigned docking accessory in a brick form
factor . It is compatible with all past and future Surface models with a SurfaceConnect side port , previously used to connect a wall charger or Docking Station
accessory : Surface Pro 3 , 4 and Surface Book . The Surface Dock will have 2 Mini DisplayPorts , 1 Gigabit Ethernet , 4 USB 3.0 , and 1 audio out ports .
</item 4>

<item 5>
Surface Pro 4
Although Surface Pro 4 is backward compatible with Type Cover accessory of Surface Pro 3 , an attachable keyboard which doubles as a screen protector , the
Surface Pro 4 Type Cover has been announced with and without a fingerprint ID sensor . The new Type Cover is thinner and lighter than its predecessor , has
improved magnetic stability for lap use , a mechanical keyboard with improved key spacing , as well as a larger touchpad . An updated version of Surface Pen is
included with the Surface Pro 4 , which has 1024 levels of pressure sensitivity and is heavier with a rubberized tip . However , the new pen has only one button
on the side rather than the previous pen 's two . There is a eraser on the end that doubles as a button , which may perform different tasks , like opening the
OneNote app or activating Cortana , and can be customized using the Surface App . Issues ( edit ) The Surface Pro 4 is known to have wide spread flicker issues
with the display named as Flickergate after the independent website flickergate.com which was sat up by the affected users after getting no fix from Microsoft .
</item 5>

<item 6>
Surface Pro 4
256 GB , 512 GB , or 1 TB Display 12.3 inches ( 31 cm ) 2736x1824 ( 267ppi ) PixelSense display with 3 : 2 aspect ratio Graphics m3 : Intel HD graphics 515 i5 :
Intel HD graphics 520 i7 : Intel Iris 540 graphics 292.1 millimetres ( 11.50 in ) ( width ) 201.42 millimetres ( 7.930 in ) ( height ) 8.45 millimetres ( 0.333
in ) ( depth ) Weight m3 : 766 grams ( 1.689 lb ) i5 : 786 grams ( 1.733 lb ) i7 : 786 grams ( 1.733 lb ) Predecessor Surface Pro 3 Successor Surface Pro ( 5th
generation ) This article is part of a series on the Microsoft Surface Surface Surface Pro Pro 2 Pro 3 Pro 4 Pro ( 2017 ) Surface Book Surface Laptop Surface
Studio Surface Hub Accessories Surface Pen Covers Dock Dial The Surface Pro 4 is the fourth - generation Surface - series 2 - in - 1 detachable , designed ,
developed ,
</item 6>

<item 7>
Surface Pro 4
Microsoft 's spokesperson acknowledged the issue stating : `` We are aware that some customers have experienced a screen flicker on Surface Pro 4 and are
monitoring the situation closely . Customers impacted by this should contact Microsoft support . '' Microsoft has stated that bad batteries , pens and Type
Covers may be repaired under warranty . Reception ( edit ) The Surface Pro 4 received generally positive reviews from technology critics . Most praise a sharper
and larger display compared to the one found in the predecessor , redesigned cooling system , improved technical specifications , and an improved Type Cover .
The common disadvantages found by reviewers were that the Type Cover is still a separate purchase , the relatively modest performance of the Intel Core m3 chip
, and modest battery life . Timeline ( edit ) Source : Microsoft Devices Blog References ( edit ) Jump up ^ `` Microsoft Surface Pro 4 announced with new
Surface Pen , starts at $899 '' . The Verge . Jump up ^ `` Here are the details of the Surface Book and Surface Pro 4 chips , and why they matter '' . Jump up ^
`` ARK Intel Core m3 Specifications '' . Jump up ^ `` ARK Intel Core i5 Specifications '' .
</item 7>

<item 8>
Surface Pro 4
Surface Pro 4 - wikipedia Surface Pro 4 Jump to : navigation , search Surface Pro 4 Developer Microsoft Product family Surface Type 2 - in - 1 detachable
Generation 4th Release date October 26 , 2015 Introductory price $899 ( £ 749 ) Operating system Windows 10 Pro CPU Intel Skylake low - voltage dual - core : m3
- 6Y30 900 MHz up to 2.2 GHz , 4 MB cache , 4.5 W i5 - 6300U 2.4 up to 3.0 GHz , 3 MB cache , 15 W i7 - 6650U 2.2 up to 3.4 GHz , 4 MB cache , 15 W Memory 4 GB
, 8 GB , or 16 GB Storage PCI - Express SSD : 128 GB , 256 GB , 512 GB , or 1 TB Display 12.
</item 8>

<item 9>
Surface Pro 4
Microsoft subsequently developed a fix that was made available on February 17 , 2016 . Features ( edit ) Hardware ( edit ) The Surface Pro 4 is the same size as
the Surface Pro 3 , but has a thinner screen bezel which allows for a display of a slightly greater size of 12.3 inches ( 31 cm ) . The screen resolution is
also greater than the Surface Pro 3 's , at 2736x1824 at 267 PPI , with the same aspect ratio of 3 : 2 and 10 - point multi-touch . The chassis is 0.03 inches (
0.76 mm ) thinner and 0.03 pounds ( 14 g ) lighter than the Surface Pro 3 . The cooling system of the 2 - in - 1 has been redesigned and dubbed hybrid liquid
cooling system . It includes heat pipes with a flowing liquid , which is meant to avoid the use of the internal fan when the device is used for less demanding
tasks such as web browsing .
</item 9>

<item 10>
Surface Pro 4
( hide ) Surface Pro 4 Configuration Options Price Tier ( USD ) CPU Integrated GPU RAM Internal Storage 899 Intel Core m3 - 6Y30 ( 0.9 to 2.2 GHz ) HD 515 4 GB
128 GB 999 Intel Core i5 - 6300U ( 2.4 to 3.0 GHz ) HD 520 1299 8 GB 256 GB 1499 16 GB 1699 8 GB 512 GB 1899 16 GB 1599 Intel Core i7 - 6650U ( 2.2 to 3.4 GHz )
Iris 540 8 GB 256 GB 1799 16 GB 2199 512 GB 2699 1 TB Software ( edit ) All Surface Pro 4 models come with a 64 - bit version of Windows 10 Pro and a Microsoft
Office 30 - day trial . Windows 10 comes pre-installed with Mail , Calendar , People , Xbox ( app ) , Photos , Movies and TV , Groove , and Microsoft Edge .
With Windows 10 the Tablet mode is available when the Type Cover is detached from the device .
</item 10>
=== END ITEM id=de0b06f8d01373ea ===

=== ITEM id=171189a5d365489a ===
Gold sentences and facts:
Sentence 0: Within the oral mucosa ( a mucous membrane ) lining the mouth and also on the tongue and palates and mouth floor , are the minor salivary glands ; their secretions are mainly mucous and are innervated by the facial nerve ( the seventh cranial nerve ) . The glands also secrete amylase a first stage in the breakdown of food acting on the carbohydrate in the food to transform the starch content into maltose . There are other glands on the surface of the tongue that encircle taste buds on the back part of the tongue and these also produce lingual lipase . Lipase is a digestive enzyme that catalyses the hydrolysis of lipids ( fats ) . These glands are termed Von Ebner 's glands which have also been shown to have another function in the secretion of histatins which offer an early defense ( outside of the immune system ) against microbes in food , when it makes contact with these glands on the tongue tissue . Sensory information can stimulate the secretion of saliva providing the necessary fluid for the tongue to work with and also to ease swallowing of the food .
  Fact 0.0: The minor salivary glands are within the oral mucosa, which is a mucous membrane lining the mouth.
  Fact 0.1: The minor salivary glands are also located on the tongue, the palates, and the mouth floor.
  Fact 0.2: The secretions of the minor salivary glands are mainly mucous.
  Fact 0.3: The minor salivary glands are innervated by the facial nerve.
  Fact 0.4: The facial nerve is the seventh cranial nerve.
  Fact 0.5: The minor salivary glands also secrete amylase.
  Fact 0.6: Amylase is a first stage in the breakdown of food.
  Fact 0.7: Amylase acts on the carbohydrate in food to transform the starch content into maltose.
  Fact 0.8: Other glands on the surface of the tongue encircle taste buds on the back part of the tongue.
  Fact 0.9: These tongue glands also produce lingual lipase.
  Fact 0.10: Lipase is a digestive enzyme.
  Fact 0.11: Lipase catalyses the hydrolysis of lipids (fats).
  Fact 0.12: The tongue glands that produce lingual lipase are termed Von Ebner's glands.
  Fact 0.13: Von Ebner's glands have also been shown to have another function in the secretion of histatins.
  Fact 0.14: Histatins offer an early defense against microbes in food, outside of the immune system.
  Fact 0.15: Histatins act against microbes in food when the food makes contact with the glands on the tongue tissue.
  Fact 0.16: Sensory information can stimulate the secretion of saliva.
  Fact 0.17: Saliva provides the necessary fluid for the tongue to work with.
  Fact 0.18: Saliva also eases swallowing of the food.

Retrieved items:
<item 1>
Human digestive system
The pancreas produces and releases important digestive enzymes in the pancreatic juice that it delivers to the duodenum . The pancreas lies below and at the
back of the stomach . It connects to the duodenum via the pancreatic duct which it joins near to the bile duct 's connection where both the bile and pancreatic
juice can act on the chyme that is released from the stomach into the duodenum . Aqueous pancreatic secretions from pancreatic duct cells contain bicarbonate
ions which are alkaline and help with the bile to neutralise the acidic chyme that is churned out by the stomach . The pancreas is also the main source of
enzymes for the digestion of fats and proteins . Some of these are released in response to the production of CKK in the duodenum . ( The enzymes that digest
polysaccharides , by contrast , are primarily produced by the walls of the intestines . ) The cells are filled with secretory granules containing the precursor
digestive enzymes . The major proteases , the pancreatic enzymes which work on proteins , are trypsinogen and chymotrypsinogen . Elastase is also produced .
</item 1>

<item 2>
Human digestive system
Elastase is also produced . Smaller amounts of lipase and amylase are secreted . The pancreas also secretes phospholipase A2 , lysophospholipase , and
cholesterol esterase . The precursor zymogens , are inactive variants of the enzymes ; which avoids the onset of pancreatitis caused by autodegradation . Once
released in the intestine , the enzyme enteropeptidase present in the intestinal mucosa activates trypsinogen by cleaving it to form trypsin ; further cleavage
results in chymotripsin . Lower gastrointestinal tract ( edit ) Main article : Gastrointestinal tract The lower gastrointestinal tract ( GI ) , includes the
small intestine and all of the large intestine . The intestine is also called the bowel or the gut . The lower GI starts at the pyloric sphincter of the stomach
and finishes at the anus . The small intestine is subdivided into the duodenum , the jejunum and the ileum . The cecum marks the division between the small and
large intestine . The large intestine includes the rectum and anal canal .
</item 2>

<item 3>
Small intestine
This is because the cellulose is made out of beta - glucose , making the inter-monosaccharidal bindings different from the ones present in starch , which
consists of alpha - glucose . Humans lack the enzyme for splitting the beta - glucose - bonds , something reserved for herbivores and bacteria from the large
intestine . Absorption ( edit ) Digested food is now able to pass into the blood vessels in the wall of the intestine through either diffusion or active
transport . The small intestine is the site where most of the nutrients from ingested food are absorbed . The inner wall , or mucosa , of the small intestine is
lined with simple columnar epithelial tissue . Structurally , the mucosa is covered in wrinkles or folds called plicae circulares , which are considered
permanent features in the wall of the organ . They are distinct from rugae which are considered non-permanent or temporary allowing for distention and
contraction . From the plicae circulares project microscopic finger - like pieces of tissue called villi ( Latin for `` shaggy hair '' ) . The individual
epithelial cells also have finger - like projections known as microvilli .
</item 3>

<item 4>
Human digestive system
Chyle is then transported through the lymphatic system to the rest of the body . The suspensory muscle marks the end of the duodenum and the division between
the upper gastrointestinal tract and the lower GI tract . The digestive tract continues as the jejunum which continues as the ileum . The jejunum , the
midsection of the small intestine contains circular folds , flaps of doubled mucosal membrane which partially encircle and sometimes completely encircle the
lumen of the intestine . These folds together with villi serve to increase the surface area of the jejunum enabling an increased absorption of digested sugars ,
amino acids and fatty acids into the bloodstream . The circular folds also slow the passage of food giving more time for nutrients to be absorbed . The last
part of the small intestine is the ileum . This also contains villi and vitamin B12 ; bile acids and any residue nutrients are absorbed here . When the chyme is
exhausted of its nutrients the remaining waste material changes into the semi-solids called feces , which pass to the large intestine , where bacteria in the
gut flora further break down residual proteins and starches .
</item 4>

<item 5>
Human digestive system
Cystic duct Common bile duct Ampulla of Vater Sphincter of Oddi Cells Cholecystocyte Pancreas Gross Tail Body Neck Head ( Uncinate process ) Ducts main
accessory Microanatomy Pancreatic islets Centroacinar cell Stellate cell Physiology of the gastrointestinal system GI tract Upper Exocrine Chief cells
Pepsinogen Parietal cells Gastric acid Intrinsic factor Foveolar cells HCO Mucus Goblet cells Mucus Processes Swallowing Vomiting Fluids Saliva Gastric acid
Lower Enteric nervous system Submucous plexus Myenteric plexus Endocrine / paracrine G cells gastrin D cells somatostatin ECL cells Histamine enterogastrone : I
cells CCK K cells GIP S cells secretin Enteroendocrine cells Enterochromaffin cell APUD cell Fluids Intestinal juice Processes Segmentation contractions
Migrating motor complex Borborygmus Defecation Either / both Processes Peristalsis ( Interstitial cell of Cajal Basal electrical rhythm ) Gastrocolic reflex
Digestion Enterocyte Accessory Fluids Bile Pancreatic juice Processes
</item 5>

<item 6>
Small intestine
By week 10 , the loop retracts back into the abdomen . Between weeks six and ten the small intestine rotates anticlockwise , as viewed from the front of the
embryo . It rotates a further 180 degrees after it has moved back into the abdomen . This process creates the twisted shape of the large intestine . Function (
edit ) Food from the stomach is allowed into the duodenum through the pylorus by a muscle called the pyloric sphincter . Digestion ( edit ) The small intestine
is where most chemical digestion takes place . Many of the digestive enzymes that act in the small intestine are secreted by the pancreas and liver and enter
the small intestine via the pancreatic duct . Pancreatic enzymes and bile from the gallbladder enter the small intestine in response to the hormone
cholecystokinin , which is produced in the small intestine in response to the presence of nutrients . Secretin , another hormone produced in the small intestine
, causes additional effects on the pancreas , where it promotes the release of bicarbonate into the duodenum in order to neutralize the potentially harmful acid
coming from the stomach .
</item 6>

<item 7>
Human digestive system
This breaks down fats to some degree though is not as efficient as the pancreatic lipase . The pylorus , the lowest section of the stomach which attaches to the
duodenum via the pyloric canal , contains countless glands which secrete digestive enzymes including gastrin . After an hour or two , a thick semi-liquid called
chyme is produced . When the pyloric sphincter , or valve opens , chyme enters the duodenum where it mixes further with digestive enzymes from the pancreas ,
and then passes through the small intestine , where digestion continues . When the chyme is fully digested , it is absorbed into the blood . 95 % of absorption
of nutrients occurs in the small intestine . Water and minerals are reabsorbed back into the blood in the colon of the large intestine , where the environment
is slightly acidic . Some vitamins , such as biotin and vitamin K produced by bacteria in the gut flora of the colon are also absorbed . The parietal cells in
the fundus of the stomach , produce a glycoprotein called intrinsic factor which is essential for the absorption of vitamin B12 .
</item 7>

<item 8>
Human digestive system
This produces a bolus which can be swallowed down the esophagus and into the stomach . Here it is mixed with gastric juice until it passes into the duodenum
where it is mixed with a number of enzymes produced by the pancreas . Saliva also contains a catalytic enzyme called amylase which starts to act on food in the
mouth . Another digestive enzyme called lingual lipase is secreted by some of the lingual papillae on the tongue and also from serous glands in the main
salivary glands . Digestion is helped by the mastication of food by the teeth and also by the muscular actions of peristalsis and segmentation contractions .
Gastric juice in the stomach is essential for the continuation of digestion as is the production of mucus in the stomach . Peristalsis is the rhythmic
contraction of muscles that begins in the esophagus and continues along the wall of the stomach and the rest of the gastrointestinal tract . This initially
results in the production of chyme which when fully broken down in the small intestine is absorbed as chyle into the lymphatic system . Most of the digestion of
food takes place in the small intestine .
</item 8>

<item 9>
Small intestine
`` Small bowel review : Normal physiology , part 2 '' . Dig Dis Sci. 48 ( 8 ) : 1565 -- 81 . doi : 10.1023 / A : 1024724109128 . PMID 12924652 . External links
( edit ) Small intestine at the Human Protein Atlas ( hide ) Anatomy of the gastrointestinal tract , excluding the mouth Upper Pharynx Muscles Spaces
peripharyngeal retropharyngeal parapharyngeal retrovisceral danger prevertebral Pterygomandibular raphe Pharyngeal raphe Buccopharyngeal fascia Pharyngobasilar
fascia Piriform sinus Esophagus Sphincters upper lower glands Stomach Curvatures greater lesser Angular incisure Cardia Body Fundus Pylorus antrum canal
sphincter Gastric mucosa Gastric folds Microanatomy Gastric pits Gastric glands Cardiac glands Fundic glands Pyloric glands Foveolar cell Parietal cell Gastric
chief cell Enterochromaffin - like cell Lower Small intestine Microanatomy Intestinal villus Intestinal gland Enterocyte Enteroendocrine cell
</item 9>

<item 10>
Human digestive system
The liquid quality of the saliva will help in the softening of the food and its enzyme content will start to break down the food whilst it is still in the mouth
. The first part of the food to be broken down is the starch of carbohydrates ( by the enzyme amylase in the saliva ) . The tongue is attached to the floor of
the mouth by a ligamentous band called the frenum and this gives it great mobility for the manipulation of food ( and speech ) ; the range of manipulation is
optimally controlled by the action of several muscles and limited in its external range by the stretch of the frenum . The tongue 's two sets of muscles , are
four intrinsic muscles that originate in the tongue and are involved with its shaping , and four extrinsic muscles originating in bone that are involved with
its movement . Taste ( edit ) Main article : Taste Cross section of circumvallate papilla showing arrangement of nerves and taste buds Taste is a form of
chemoreception that takes place in the specialised taste receptors , contained in structures called taste buds in the mouth . Taste buds are mainly on the upper
surface ( dorsum ) of the tongue .
</item 10>

<item 11>
Small intestine
The three major classes of nutrients that undergo digestion are proteins , lipids ( fats ) and carbohydrates : Proteins are degraded into small peptides and
amino acids before absorption . Chemical breakdown begins in the stomach and continues in the small intestine . Proteolytic enzymes , including trypsin and
chymotrypsin , are secreted by the pancreas and cleave proteins into smaller peptides . Carboxypeptidase , which is a pancreatic brush border enzyme , splits
one amino acid at a time . Aminopeptidase and dipeptidase free the end amino acid products . Lipids ( fats ) are degraded into fatty acids and glycerol .
Pancreatic lipase breaks down triglycerides into free fatty acids and monoglycerides . Pancreatic lipase works with the help of the salts from the bile secreted
by the liver and stored in the gall bladder . Bile salts attach to triglycerides to help emulsify them , which aids access by pancreatic lipase .
</item 11>

<item 12>
Small intestine
Lower Small intestine Microanatomy Intestinal villus Intestinal gland Enterocyte Enteroendocrine cell Goblet cell Paneth cell Duodenum Suspensory muscle Major
duodenal papilla Minor duodenal papilla Duodenojejunal flexure Brunner 's glands Jejunum No substructures Ileum Ileocecal valve Peyer 's patches Microfold cell
Large intestine Cecum Appendix Colon Ascending colon Hepatic flexure Transverse colon Splenic flexure Descending colon Sigmoid colon Continuous taenia coli
haustra epiploic appendix Rectum Transverse folds Ampulla Anal canal Anus Anal columns Anal valves Anal sinuses Pectinate line Internal anal sphincter
Intersphincteric groove External anal sphincter Wall Serosa / Adventitia Subserosa Muscular layer Submucosa Circular folds Mucosa Muscularis mucosa GND :
4013218 - 3 NDL : 00987719 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Small_intestine&oldid=837499657 '' Categories : Abdomen Digestive system
Organs ( anatomy ) Hidden categories : Pages with unresolved properties CS1
</item 12>

<item 13>
Human digestive system
They produce about 70 % of the oral cavity saliva . The third pair are the sublingual glands located underneath the tongue and their secretion is mainly mucous
with a small percentage of saliva . Within the oral mucosa ( a mucous membrane ) lining the mouth and also on the tongue and palates and mouth floor , are the
minor salivary glands ; their secretions are mainly mucous and are innervated by the facial nerve ( the seventh cranial nerve ) . The glands also secrete
amylase a first stage in the breakdown of food acting on the carbohydrate in the food to transform the starch content into maltose . There are other glands on
the surface of the tongue that encircle taste buds on the back part of the tongue and these also produce lingual lipase . Lipase is a digestive enzyme that
catalyses the hydrolysis of lipids ( fats ) . These glands are termed Von Ebner 's glands which have also been shown to have another function in the secretion
of histatins which offer an early defense ( outside of the immune system ) against microbes in food , when it makes contact with these glands on the tongue
tissue .
</item 13>

<item 14>
Small intestine
This occurs because the lipase is water - soluble but the fatty triglycerides are hydrophobic and tend to orient towards each other and away from the watery
intestinal surroundings . The bile salts emulsify the triglycerides in the watery surroundings until the lipase can break them into the smaller components that
are able to enter the villi for absorption . Some carbohydrates are degraded into simple sugars , or monosaccharides ( e.g. , glucose ) . Pancreatic amylase
breaks down some carbohydrates ( notably starch ) into oligosaccharides . Other carbohydrates pass undigested into the large intestine and further handling by
intestinal bacteria . Brush border enzymes take over from there . The most important brush border enzymes are dextrinase and glucoamylase , which further break
down oligosaccharides . Other brush border enzymes are maltase , sucrase and lactase . Lactase is absent in some adult humans and , for them , lactose , like
most poly - saccharides , is not digested in the small intestine . Some carbohydrates , such as cellulose , are not digested at all , despite being made of
multiple glucose units .
</item 14>

<item 15>
Human digestive system
Their secretions are vital to the functioning of the organ . There are many specialised cells of the GI tract . These include the various cells of the gastric
glands , taste cells , pancreatic duct cells , enterocytes and microfold cells . Some parts of the digestive system are also part of the excretory system ,
including the large intestine . Mouth ( edit ) The mouth is the first part of the gastrointestinal tract and is equipped with several structures that begin the
first processes of digestion . These include salivary glands , teeth and the tongue . The mouth consists of two regions ; the vestibule and the oral cavity
proper . The vestibule is the area between the teeth , lips and cheeks , and the rest is the oral cavity proper . Most of the oral cavity is lined with oral
mucosa , a mucous membrane that produces a lubricating mucus , of which only a small amount is needed . Mucous membranes vary in structure in the different
regions of the body but they all produce a lubricating mucus , which is either secreted by surface cells or more usually by underlying glands . The mucous
membrane in the mouth continues as the thin mucosa which lines the bases of the teeth .
</item 15>

<item 16>
Human digestive system
The mucus component lubricates the walls of the intestine . When the digested food particles are reduced enough in size and composition , they can be absorbed
by the intestinal wall and carried to the bloodstream . The first receptacle for this chyme is the duodenal bulb . From here it passes into the first of the
three sections of the small intestine , the duodenum . ( The next section is the jejunum and the third is the ileum ) . The duodenum is the first and shortest
section of the small intestine . It is a hollow , jointed C - shaped tube connecting the stomach to the jejunum . It starts at the duodenal bulb and ends at the
suspensory muscle of duodenum . The attachment of the suspensory muscle to the diaphragm is thought to help the passage of food by making a wider angle at its
attachment . Most food digestion takes place in the small intestine . Segmentation contractions act to mix and move the chyme more slowly in the small intestine
allowing more time for absorption ( and these continue in the large intestine ) .
</item 16>

<item 17>
Human digestive system
The large intestine includes the rectum and anal canal . Small intestine ( edit ) Lower GI tract - 3 ) Small intestine ; 5 ) Cecum ; 6 ) Large intestine
Duodenum Food starts to arrive in the small intestine one hour after it is eaten , and after two hours the stomach has emptied . Until this time the food is
termed a bolus . It then becomes the partially digested semi-liquid termed chyme . In the small intestine , the pH becomes crucial ; it needs to be finely
balanced in order to activate digestive enzymes . The chyme is very acidic , with a low pH , having been released from the stomach and needs to be made much
more alkaline . This is achieved in the duodenum by the addition of bile from the gall bladder combined with the bicarbonate secretions from the pancreatic duct
and also from secretions of bicarbonate - rich mucus from duodenal glands known as Brunner 's glands . The chyme arrives in the intestines having been released
from the stomach through the opening of the pyloric sphincter . The resulting alkaline fluid mix neutralises the gastric acid which would damage the lining of
the intestine .
</item 17>

<item 18>
Human digestive system
Most of the digestion of food takes place in the small intestine . Water and some minerals are reabsorbed back into the blood in the colon of the large
intestine . The waste products of digestion ( feces ) are defecated from the anus via the rectum . Contents ( hide ) 1 Components 1.1 Mouth 1.1. 1 Salivary
glands 1.1. 1.1 Saliva 1.1. 2 Tongue 1.1. 2.1 Taste 1.1. 3 Teeth 1.1. 4 Epiglottis 1.2 Pharynx 1.3 Esophagus 1.4 Diaphragm 1.5 Stomach 1.6 Spleen 1.7 Liver 1.7.
1 Bile 1.7. 2 Gallbladder 1.8 Pancreas 1.9 Lower gastrointestinal tract 1.9. 1 Small intestine 1.9. 2 Cecum 1.9.
</item 18>

<item 19>
Human digestive system
Sensory information can stimulate the secretion of saliva providing the necessary fluid for the tongue to work with and also to ease swallowing of the food .
Saliva ( edit ) Main article : Saliva Saliva moistens and softens food , and along with the chewing action of the teeth , transforms the food into a smooth
bolus . The bolus is further helped by the lubrication provided by the saliva in its passage from the mouth into the esophagus . Also of importance is the
presence in saliva of the digestive enzymes amylase and lipase . Amylase starts to work on the starch in carbohydrates , breaking it down into the simple sugars
of maltose and dextrose that can be further broken down in the small intestine . Saliva in the mouth can account for 30 % of this initial starch digestion .
Lipase starts to work on breaking down fats . Lipase is further produced in the pancreas where it is released to continue this digestion of fats . The presence
of salivary lipase is of prime importance in young babies whose pancreatic lipase has yet to be developed .
</item 19>

<item 20>
Human digestive system
excluding the mouth Upper Pharynx Muscles Spaces peripharyngeal retropharyngeal parapharyngeal retrovisceral danger prevertebral Pterygomandibular raphe
Pharyngeal raphe Buccopharyngeal fascia Pharyngobasilar fascia Piriform sinus Esophagus Sphincters upper lower glands Stomach Curvatures greater lesser Angular
incisure Cardia Body Fundus Pylorus antrum canal sphincter Gastric mucosa Gastric folds Microanatomy Gastric pits Gastric glands Cardiac glands Fundic glands
Pyloric glands Foveolar cell Parietal cell Gastric chief cell Enterochromaffin - like cell Lower Small intestine Microanatomy Intestinal villus Intestinal gland
Enterocyte Enteroendocrine cell Goblet cell Paneth cell Duodenum Suspensory muscle Major duodenal papilla Minor duodenal papilla Duodenojejunal flexure Brunner
's glands Jejunum No substructures Ileum Ileocecal valve Peyer 's patches Microfold cell Large intestine Cecum Appendix Colon Ascending colon Hepatic flexure
Transverse colon Splenic flexure
</item 20>
=== END ITEM id=171189a5d365489a ===
