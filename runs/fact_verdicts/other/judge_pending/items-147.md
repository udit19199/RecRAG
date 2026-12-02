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

=== ITEM id=1675c05422876336 ===
Gold sentences and facts:
Sentence 0:  One of only three writers to win the Pulitzer Prize for Fiction more than once (the others were Booth Tarkington and William Faulkner), Updike published more than twenty novels, more than a dozen short-story collections, as well as poetry, art and literary criticism and children's books during his career.
  Fact 0.0: Updike was one of only three writers to win the Pulitzer Prize for Fiction more than once.
  Fact 0.1: The other two writers who won the Pulitzer Prize for Fiction more than once were Booth Tarkington and William Faulkner.
  Fact 0.2: Updike published more than twenty novels during his career.
  Fact 0.3: Updike published more than a dozen short-story collections during his career.
  Fact 0.4: Updike published poetry during his career.
  Fact 0.5: Updike published art and literary criticism during his career.
  Fact 0.6: Updike published children's books during his career.
Sentence 1:  Seventeen of his novels were bestsellers, and more than 100 million copies of his books are in print.
  Fact 1.0: Seventeen of Updike's novels were bestsellers.
  Fact 1.1: More than 100 million copies of Updike's books are in print.

Retrieved items:
<item 1>
Joe McGinniss
Joseph R. McGinniss, Sr. (December 9, 1942 – March 10, 2014), known as Joe McGinniss, was an American non-fiction writer and novelist.

 The author of twelve books, he first came to prominence with the best-selling "The Selling of the President 1968" which described the marketing of
then-presidential candidate Richard Nixon.

 He is popularly known for his trilogy of bestselling true crime books — "Fatal Vision", "Blind Faith" and "Cruel Doubt" — which were adapted into TV miniseries
in the 1980s and 90s.

 His last book was "The Rogue: Searching for the Real Sarah Palin", an account of Sarah Palin, the former governor of Alaska who was the 2008 Republican
vice-presidential nominee.
</item 1>

<item 2>
Bernard Malamud
Bernard Malamud (April 26, 1914 – March 18, 1986) was an American novelist and short story writer.

 Along with Saul Bellow and Philip Roth, he was one of the best known American Jewish authors of the 20th century.

 His baseball novel, "The Natural", was adapted into a 1984 film starring Robert Redford.

 His 1966 novel "The Fixer" (also filmed), about antisemitism in Tsarist Russia, won both the National Book Award and the Pulitzer Prize.
</item 2>

<item 3>
Tom Clancy's Net Force Explorers: Death Match
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 3>

<item 4>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 4>

<item 5>
Tom Clancy
Thomas Leo "Tom" Clancy Jr. (April 12, 1947 – October 1, 2013) was an American novelist best known for his technically detailed espionage and military-science
story lines set during and after the Cold War.

 Seventeen of his novels were bestsellers, and more than 100 million copies of his books are in print.

 His name was also used on movie scripts written by ghost writers, nonfiction books on military subjects, and video games.

 He was a part-owner of the Baltimore Orioles and vice-chairman of their community activities and public affairs committees.
</item 5>

<item 6>
Orson Scott Card
Orson Scott Card (born August 24, 1951) is an American novelist, critic, public speaker, essayist, and columnist.

 He writes in several genres but is known best for science fiction.

 His novel "Ender's Game" (1985) and its sequel "Speaker for the Dead" (1986) both won Hugo and Nebula Awards, making Card the only author to win both science
fiction's top U.S. prizes in consecutive years.

 A feature film adaptation of "Ender's Game", which Card co-produced, was released in late October 2013 in Europe and on November 1, 2013, in North America.
</item 6>

<item 7>
Tom Clancy's Net Force Explorers: Deathworld
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 7>

<item 8>
Tom Clancy's Rainbow 6: Patriots
Tom Clancy's Rainbow 6: Patriots is a cancelled first-person shooter video game, part of the "Tom Clancy's Rainbow Six" series, announced on the cover of the
December 2011 issue of "Game Informer".

 It was to be published by Ubisoft, and was developed by the company's Montreal studio, with additional development by Ubisoft Toronto and Red Storm
Entertainment.

 Due to the death of Tom Clancy in October 2013, concern was raised that this game would become the last to bear his name.

 Ubisoft has since stated that they will continue putting Tom Clancy's name on future Tom Clancy titles out of respect for the late author.
</item 8>

<item 9>
David Ignatius
David R. Ignatius (May 26, 1950), is an American journalist and novelist.

 He is an associate editor and columnist for "The Washington Post".

 He also co-hosts PostGlobal, an online discussion of international issues at Washingtonpost.com, with Fareed Zakaria.

 He has written nine novels, including "Body of Lies", which director Ridley Scott adapted into a film.

 He is a former Adjunct Lecturer at the Kennedy School of Government at Harvard University and currently Senior Fellow to the Future of Diplomacy Program.

 He has received numerous honors, including the Legion of Honor from the French Republic, the Urbino World Press Award from the Italian Republic, and a lifetime
achievement award from the International Committee for Foreign Journalism.
</item 9>

<item 10>
Michael Cunningham
Michael Cunningham (born November 6, 1952) is a U.S. novelist and screenwriter.

 He is best known for his 1998 novel "The Hours", which won the Pulitzer Prize for Fiction and the PEN/Faulkner Award in 1999.

 Cunningham is a senior lecturer of creative writing at Yale University.
</item 10>

<item 11>
John Updike
John Hoyer Updike (March 18, 1932 – January 27, 2009) was an American novelist, poet, short story writer, art critic, and literary critic.

 One of only three writers to win the Pulitzer Prize for Fiction more than once (the others were Booth Tarkington and William Faulkner), Updike published more
than twenty novels, more than a dozen short-story collections, as well as poetry, art and literary criticism and children's books during his career.
</item 11>

<item 12>
William Gibson
William Ford Gibson (born March 17, 1948) is an American-Canadian speculative fiction writer and essayist widely credited with pioneering the science fiction
subgenre known as cyberpunk.

 Beginning his writing career in the late 1970s, his early works were noir, near-future stories that explored the effects of technology, cybernetics, and
computer networks on humans—a "combination of lowlife and high tech"—and helped to create an iconography for the information age before the ubiquity of the
Internet in the 1990s.

 Gibson notably coined the term "cyberspace" in his short story "Burning Chrome" (1982) and later popularized the concept in his acclaimed debut novel
"Neuromancer" (1984).

 These early works have been credited with "renovating" science fiction literature after it had fallen largely into insignificance in the 1970s.
</item 12>

<item 13>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 13>

<item 14>
Tom Clancy's Net Force Explorers: High Wire
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 14>

<item 15>
Tom Clancy's Net Force Explorers: Safe House
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 15>

<item 16>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 16>

<item 17>
Joel Snape
Joel Snape (born 28 February 1979) is an English author.

 He is most famous for having written the Dylan Douglas series, described by the Daily Telegraph as having the "flavour of a junior Martin Amis."

 He is also GMA-nominated contributor to the UK's Official PlayStation Magazine and unofficial PlayStation magazine PSM3, has written for Venue, and previously
worked as The Boy Next Door, an agony uncle for J-17.

 He was the second person in the world to buy a PlayStation 3 commercially, and is currently the editor at large of the UK edition of Men's Fitness magazine.
</item 17>

<item 18>
George Orwell bibliography
The bibliography of George Orwell includes journalism, essays, novels and non-fiction books written by the British writer Eric Blair (1903–50), either under his
own name or, more usually, under his pen name George Orwell.

 Orwell was a prolific writer on topics related to contemporary English society and literary criticism, whom the British newsweekly "The Economist" in 2008
declared "perhaps the 20th century's best chronicler of English culture."

 His non-fiction cultural and political criticism constitutes the majority of his work, but Orwell also wrote in several genres of fictional literature.
</item 18>

<item 19>
Tom Clancy's Net Force Explorers: Gameprey
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 19>

<item 20>
Tom Clancy's Net Force Explorers: Duel Identity
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 20>
=== END ITEM id=1675c05422876336 ===

=== ITEM id=65d808688c720ca6 ===
Gold sentences and facts:
Sentence 0: Eriogonum is the scientific name for a genus of flowering plants in the family Polygonaceae.
  Fact 0.0: Eriogonum is the scientific name for a genus of flowering plants.
  Fact 0.1: The genus Eriogonum is in the family Polygonaceae.
Sentence 1: Aloinopsis is a genus of ice plants from South Africa.
  Fact 1.0: Aloinopsis is a genus of ice plants.
  Fact 1.1: The Aloinopsis ice plants come from South Africa.

Retrieved items:
<item 1>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 1>

<item 2>
Caryophyllales
Caryophyllales ( ) is an order of flowering plants that includes the cacti, carnations, amaranths, ice plants, beets, and many carnivorous plants.

 Many members are succulent, having fleshy stems or leaves.
</item 2>

<item 3>
Yucca aloifolia
Yucca aloifolia is the type species for the genus Yucca.

 Common names include aloe yucca, dagger plant, and Spanish bayonet.

 It grows in sandy soils, especially on sand dunes along the coast.

 "Yucca aloifolia" is native to the Atlantic and Gulf Coasts of the United States from southern Virginia south to Florida and west to the Texas Gulf Coast, to
Mexico along the Yucatán coast, and to Bermuda, and parts of the Caribbean.

 Normally Yucca aloifolia is grown in USDA zones 8 through 11.

 Yucca aloifolia is a popular landscape plant in beach areas along the lower East Coast from Virginia to Florida.
</item 3>

<item 4>
Agastache urticifolia
Agastache urticifolia is a species of flowering plant in the mint family known by the common name nettleleaf giant hyssop or horse mint.

 It is native to western North America from British Columbia to California to Colorado, where it grows in many habitat types.

 This is an aromatic perennial herb growing an erect stem with widely spaced leaves, each lance-shaped to nearly triangular and toothed.

 The leaves are up to 8 centimeters long and 7 wide.

 The inflorescence is a dense spike of many flowers.

 Each flower has long sepals tipped with bright purple and tubular corollas in shades of pink and purple.

 The fruit is a light brown, fuzzy nutlet about 2 millimeters long.

 The plant was used medicinally by several Native American groups, especially the leaves.
</item 4>

<item 5>
Eriogonum heracleoides
Eriogonum heracleoides (common names parsnipflower buckwheat, whorled buckwheat, and Wyeth buckwheat) has many flowering clusters that are cream or off-white in
color.

 Its usual habitat is rocky areas such as sagebrush deserts and Ponderosa pine forests.

 Parsnipflower buckwheat is in the genus "Eriogonum" and the family Polygonaceae which is a family of plants known as the "knotweed family".

 It inhabits much of the western part of the United States.
</item 5>

<item 6>
Aloinopsis
Aloinopsis is a genus of ice plants from South Africa.
</item 6>

<item 7>
Conicosia
Conicosia is a genus of succulent plants in the ice plant family native to southern Africa.

 They are known commonly as narrow-leafed ice plants.

 These are relatively short-lived perennials with underground stems and tentacle-shaped, dull-pointed triangular leaves.

 They bear large tubular flowers often exceeding 10 centimeters in width, with up to 250 fringelike petals arranged in a ring around a center with hundreds of
stamens.

 The fruit is a capsule which opens when it gets wet, slowly releasing the hundreds of tiny seeds as they fall out of its drying flesh.
</item 7>

<item 8>
Alismataceae
The water-plantains (Alismataceae) are a family of flowering plants, comprising 11 genera and between 85 and 95 species.

 The family has a cosmopolitan distribution, with the greatest number of species in temperate regions of the Northern Hemisphere.

 Most of the species are herbaceous aquatic plants growing in marshes and ponds.
</item 8>

<item 9>
Tritoniopsis
Tritoniopsis is a genus of flowering plants in the family Iridaceae, first described as a genus in 1926.

 The entire genus is endemic to Cape Province in South Africa.

 The genus name refers to the African genus "Tritonia" and is combined with the Greek word "opsis", meaning "look-alike".
</item 9>

<item 10>
Eryngium
Eryngium is a genus of flowering plants in the family Apiaceae.

 There are about 250 species.

 The genus has a cosmopolitan distribution, with the center of diversity in South America.

 Common names include eryngo and amethyst sea holly (though the genus is not related to the true hollies, "Ilex").
</item 10>

<item 11>
Arnebia
Arnebia is a genus of flowering plants in the family Boraginaceae.
</item 11>

<item 12>
Cassiope lycopodioides
Cassiope lycopodioides, Haida Gwaii mountain-heather or clubmoss mountain heather, is a plant species native to southern Alaska, British Columbia, and the US
State of Washington.

 It is found on rocky slopes in arctic and alpine tundra at elevations up to 2000 m.

 In Washington, it is reported only from King County.

 The specific epithet ""lycopodioides"" refers to the plant's superficial resemblance to some species of clubmoss "(Lycopodium" sensu lato).
</item 12>

<item 13>
Eriogonum
Eriogonum is the scientific name for a genus of flowering plants in the family Polygonaceae.

 The genus is found in North America and is known as wild buckwheat.

 This is a highly species-rich genus, and indications are that active speciation is continuing.

 It includes some common wildflowers such as the California buckwheat ("Eriogonum fasciculatum").
</item 13>

<item 14>
Eriogonum diclinum
Eriogonum diclinum is a species of wild buckwheat known by the common name Jaynes Canyon buckwheat.

 It is native to the Klamath Mountains of northern California and southern Oregon, where it is an uncommon member of plant communities on serpentine soils.

 This is a small dioecious shrub forming low, thick mats rarely exceeding 20 centimeters in height.

 The curving, oval-shaped leaves are woolly and greenish gray in color, growing up to two centimeters long.

 The plant flowers in yellow to reddish rounded inflorescences, male plants producing clusters of staminate flowers, and female plants producing larger clusters
of pistillate flowers.
</item 14>

<item 15>
Alopecurus
Alopecurus, or foxtail grass, is a common and widespread genus of plants in the grass family.

 It is common across temperate and subtropical parts of Eurasia, northern Africa, and the Americas, as well as naturalized in Australia and on various islands.
</item 15>

<item 16>
Nerine masoniorum
Nerine masoniorum is a species of flowering plant in the family Amaryllidaceae, subfamily Amaryllidoideae, native to the eastern Cape Province of South Africa.

 It is a bulbous perennial.

 "N. masoniorum" belongs to the group of nerines that have narrow evergreen foliage.

 The thread-like leaves reach a length of 25 cm or more.

 The flowering stem is 15–25 cm tall, with up to 11 flowers arranged in an umbel.

 Each flower has six narrow pink tepals with wavy edges.

 It flowers in late summer in cultivation, the first of the nerines to do so.
</item 16>

<item 17>
Ericaceae
The Ericaceae are a family of flowering plants, commonly known as the heath or heather family, found most commonly in acid and infertile growing conditions.

 The family is large, with c. 4250 known species spread across 124 genera, making it the 14th most species-rich family of flowering plants.

 The many well-known and economically important members of the Ericaceae include the cranberry, blueberry, huckleberry, rhododendron (including azaleas), and
various common heaths and heathers ("Erica", "Cassiope", "Daboecia", and "Calluna" for example).
</item 17>

<item 18>
Colocasia
Colocasia is a genus of flowering plants in the family Araceae, native to southeastern Asia and the Indian subcontinent.

 Some species are widely cultivated and naturalized in other tropical and subtropical regions.

 Common names include tarul, karkala ko ganu, elephant-ear, taro, cocoyam, dasheen, chembu, champadhumpa, shavige gadde, and eddoe.

 Elephant-ear and cocoyam are also used for some other large-leaved genera in the Araceae, notably "Xanthosoma" and "Caladium".

 The generic name is derived from the ancient Greek word "kolokasion", which in the Greek botanist Dioscorides (1st century AD) meant the edible roots of both
"Colocasia esculenta" and "Nelumbo nucifera".

 It is thought that the edible roots of "Colocasia esculenta" have been cultivated in Asia for more than ten thousand years.

 The species "Colocasia esculenta" is an invasive species in wetlands along the American Gulf coast, where it threatens to displace native wetland plants.
</item 18>

<item 19>
Apodemia mormo
Apodemia mormo, the Mormon metalmark, is a species of metalmark butterfly (family Riodinidae).

 Its upperside is orange-brown to black, checkered with black and white spots.

 Its caterpillar host is various species of "Eriogonum" (wild buckwheat).

 Its adult food is nectar from the flowers of "Eriogonum" and other plants, especially yellow-flowered composites, such as "Senecio" and "Chrysothamnus"
(rabbitbrush).
</item 19>

<item 20>
Conophytum
Conophytum is a genus of South African and Namibian succulent plants that belong to the Aizoaceae family.

 The name is derived from the Latin “conus” (cone) and Greek “phytum” (plant).

 The plants are also known as knopies (buttons), waterblasies (water blisters), sphaeroids, conos, cone plants, dumplings, or button plants.
</item 20>
=== END ITEM id=65d808688c720ca6 ===

=== ITEM id=b5558976d9ff2153 ===
Gold sentences and facts:
Sentence 0: The Uralic languages ( / jʊəˈrælɪk / ; sometimes called Uralian languages / jʊəˈreɪliən / ) form a language family of 38 languages spoken by approximately 25 million people , predominantly in Northern Eurasia . The Uralic languages with the most native speakers are Hungarian , Finnish , and Estonian , which are the official languages of Hungary , Finland , and Estonia , respectively , and of the European Union . Other Uralic languages with significant numbers of speakers are Erzya , Moksha , Mari , Udmurt , and Komi , which are officially recognized languages in various regions of Russia .
  Fact 0.0: The Uralic languages form a language family.
  Fact 0.1: The Uralic languages are sometimes called Uralian languages.
  Fact 0.2: The Uralic language family has 38 languages.
  Fact 0.3: The Uralic languages are spoken by approximately 25 million people.
  Fact 0.4: The Uralic languages are spoken predominantly in Northern Eurasia.
  Fact 0.5: Hungarian, Finnish, and Estonian are the Uralic languages with the most native speakers.
  Fact 0.6: Hungarian is the official language of Hungary.
  Fact 0.7: Finnish is the official language of Finland.
  Fact 0.8: Estonian is the official language of Estonia.
  Fact 0.9: Hungarian, Finnish, and Estonian are official languages of the European Union.
  Fact 0.10: Erzya, Moksha, Mari, Udmurt, and Komi are other Uralic languages with significant numbers of speakers.
  Fact 0.11: Erzya, Moksha, Mari, Udmurt, and Komi are officially recognized languages in various regions of Russia.

Retrieved items:
<item 1>
Uralic languages
The Uralic languages with the most native speakers are Hungarian , Finnish , and Estonian , which are the official languages of Hungary , Finland , and Estonia
, respectively , and of the European Union . Other Uralic languages with significant numbers of speakers are Erzya , Moksha , Mari , Udmurt , and Komi , which
are officially recognized languages in various regions of Russia . The name `` Uralic '' derives from the fact that the areas where the languages are spoken are
found on both sides of the Ural Mountains . Also , the original homeland ( Urheimat ) is commonly hypothesized to be in the vicinity of the Urals . Finno -
Ugric is sometimes used as a synonym for Uralic , though Finno - Ugric is widely understood to exclude the Samoyedic languages . Scholars who do not accept the
traditional notion that Samoyedic split first from the rest of the Uralic family may treat the terms as synonymous .
</item 1>

<item 2>
Uralic languages
A number of umlaut processes are found in Livonian . In Komi , but not in Udmurt . Possible Relations with other families ( edit ) Many relationships between
Uralic and other language families have been suggested , but none of these are generally accepted by linguists at the present time . Indo - Uralic ( edit ) Main
article : Indo - Uralic languages The Indo - Uralic ( or Uralo - Indo - European ) hypothesis suggests that Uralic and Indo - European are related at a fairly
close level or , in its stronger form , that they are more closely related than either is to any other language family . Uralic -- Yukaghir ( edit ) Main
article : Uralic -- Yukaghir languages The Uralic -- Yukaghir hypothesis identifies Uralic and Yukaghir as independent members of a single language family . It
is currently widely accepted that the similarities between Uralic and Yukaghir languages are due to ancient contacts . Regardless , the hypothesis is accepted
by a few linguists and viewed as attractive by a somewhat larger number .
</item 2>

<item 3>
Uralic languages
Uralic languages Finnic Estonian Northeastern coastal South Estonian Võro Seto Finnish Kven Meänkieli Ingrian Karelian Karelian proper Livvi Ludic Livonian †
Veps Votic Sami Akkala † Inari Kainuu † Kemi † Kildin Lule Northern Pite Skolt Southern Ter Ume Mordvinic Erzya Moksha Mari Hill Mari Meadow Mari Permic Komi
Zyrian Permyak Yodzyak Udmurt Ugric Hungarian Khanty Mansi Samoyedic Enets Yurats † Nenets Forest Nenets Tundra Nenets Nganasan Kamassian † Mator † Selkup
Others Merya † Meshcherian † Muromian † † indicate extinct languages List of primary language families Africa Afro - Asiatic Austronesian Khoe Kx'a Niger --
Congo Nilo - Saharan ? Tuu Mande ? Songhay ? Ijaw ? Ubangian ? Kadu ? Isolates Bangime Hadza Jalaa Sandawe Kwadi ? Laal ?
</item 3>

<item 4>
Uralic languages
Classification ( edit ) Relative numbers of speakers of Uralic languages Hungarian 56 % Finnish 20 % Estonian 4.2 % Erzya 2.8 % Moksha 2.5 % Mari 2 % Udmurt 1.9
% Komi 1.6 % Other 8.9 % The Uralic family comprises nine undisputed groups with no consensus classification between them . ( Some of the proposals are listed
in the next section . ) An agnostic approach treats them as separate branches . Obsolete or native names are displayed in italics .
</item 4>

<item 5>
Uralic languages
The internal structure of the Uralic family has been debated since the family was first proposed . Doubts about the validity of most of the proposed higher -
order branchings ( grouping the nine undisputed families ) are becoming more common . A traditional classification of the Uralic languages has existed since the
late 19th century . It has enjoyed frequent adaptation in whole or in part in encyclopedias , handbooks , and overviews of the Uralic family . Donner 's model
is as follows : Ugric ( Ugrian ) Hungarian Ob - Ugric ( Ob Ugrian ) Khanty Mansi Finno - Permic ( Permian - Finnic ) Permic Finno - Volgaic ( Finno - Cheremisic
, Finno - Mari ) Volga - Finnic Mari Mordvinic Finno - Lappic ( Finno - Saamic , Finno - Samic ) Sami Finnic At Donner 's time , the Samoyedic languages were
still poorly known , and he was not able to address their position .
</item 5>

<item 6>
Uralic languages
These two authors were the first to outline what was to become the classification of the Finno - Ugric , and later Uralic family . This proposal received some
of its initial impetus from the fact that these languages , unlike most of the other languages spoken in Europe , are not part of what is now known as the Indo
- European family . In 1717 , Swedish professor Olof Rudbeck proposed about 100 etymologies connecting Finnish and Hungarian , of which about 40 are still
considered valid . In the same year , the German scholar Johann Georg von Eckhart , in an essay published in Leibniz 's Collectanea Etymologica , proposed for
the first time a relation to the Samoyedic languages . In 1730 , Philip Johan von Strahlenberg published his book Das Nord - und Ostliche Theil von Europa und
Asia ( The North and East Parts of Europe and Asia ) , surveying the geography , peoples and languages of Russia . All the main groups of the Uralic languages
were already identified here . Nonetheless , these relationships were not widely accepted .
</item 6>

<item 7>
Uralic languages
Isolates Bangime Hadza Jalaa Sandawe Kwadi ? Laal ? Shabo ? Sign languages Arab BANZSL French Lasima Tanzanian Others Europe and Asia Afro - Asiatic Ainu
Austroasiatic Austronesian Chukotko - Kamchatkan Dravidian Eskimo -- Aleut Great Andamanese Hmong -- Mien Hurro - Urartian Indo - European Japonic Kartvelian
Koreanic Mongolic Northeast Caucasian Northwest Caucasian Ongan Sino - Tibetan Tai -- Kadai Tungusic Turkic Tyrsenian Uralic Yeniseian Yukaghir Dené --
Yeniseian ? Altaic ? Austronesian -- Ongan ? Austro - Tai ? Sino - Austronesian ? Digaro ? Kho - Bwa ? Siangic ? Miji ? Vasconic ? Isolates Basque Burushaski
Elamite Hattic Kusunda Nihali Nivkh Sumerian Hruso ? Miju ? Puroik ?
</item 7>

<item 8>
Uralic languages
For example , the word for `` language '' is similar in Estonian ( keel ) and Mongolian ( хэл ( hel ) ) . These theories are now generally rejected and most
such similarities are attributed to language contact or coincidence . Nostratic ( edit ) Main article : Nostratic languages Nostratic associates Uralic , Indo -
European , Altaic , Dravidian , and various other language families of Asia . The Nostratic hypothesis was first propounded by Holger Pedersen in 1903 and
subsequently revived by Vladislav Illich - Svitych and Aharon Dolgopolsky in the 1960s . Eurasiatic ( edit ) Main article : Eurasiatic languages Eurasiatic
resembles Nostratic in including Uralic , Indo - European , and Altaic , but differs from it in excluding the South Caucasian languages , Dravidian , and
Afroasiatic and including Chukotko - Kamchatkan , Nivkh , Ainu , and Eskimo -- Aleut . It was propounded by Joseph Greenberg in 2000 -- 2002 .
</item 8>

<item 9>
Uralic languages
and refined in Viitso ( 2000 ) : Finno - Ugric Saamic -- Fennic ( consonant gradation ) Saamic Fennic Eastern Finno - Ugric Mordva ( node ) Mari Permian --
Ugric ( * δ > * l ) Permian Ugric ( * s * š * ś > * ɬ * ɬ * s ) Hungarian Khanty Mansi The grouping of the four bottom - level branches remains to some degree
open to interpretation , with competing models of Finno - Saamic vs. Eastern Finno - Ugric ( Mari , Mordvinic , Permic - Ugric ; * k > ɣ between vowels ,
degemination of stops ) and Finno - Volgaic ( Finno - Saamic , Mari , Mordvinic ; * δ́ > δ between vowels ) vs. Permic - Ugric . Viitso finds no evidence for a
Finno - Permic grouping .
</item 9>

<item 10>
Languages of Africa
de Língua Oficial Portuguesa ( Portuguese ) Latin Union ( Romance ) Hispanidad ( Spanish ) Turkic Council ( Turkic ) International Organization of Turkic
Culture ( Turkic ) See also Lists of languages Category : Languages LCCN : sh85001729 GND : 4120108 - 5 SUDOC : 027235920 BNF : cb119321874 ( data ) Retrieved
from `` https://en.wikipedia.org/w/index.php?title=Languages_of_Africa&oldid=819520369 '' Categories : Languages of Africa Hidden categories : CS1 Afrikaans -
language sources ( af ) Webarchive template wayback links All articles with unsourced statements Articles with unsourced statements from June 2016 Articles with
unsourced statements from February 2015 Articles with unsourced statements from December 2015 Articles with unsourced statements from January 2018 Use dmy dates
from May 2011 Wikipedia articles with LCCN identifiers Wikipedia articles with GND identifiers Wikipedia articles with BNF identifiers Talk Contents About
Wikipedia Languages Afrikaans Asturianu বাংলা Български Català Cymraeg Deutsch Español Esperanto
</item 10>

<item 11>
Uralic languages
Uralic languages - wikipedia Uralic languages Jump to : navigation , search Not to be confused with Urali language . This article needs additional citations for
verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( July 2017 ) (
Learn how and when to remove this template message ) Uralic Uralian languages Geographic distribution Central , Eastern , and Northern Europe , North Asia
Linguistic classification One of the world 's primary language families Proto - language Proto - Uralic Subdivisions Finnic Hungarian Khanty Mansi Mari
Mordvinic Permic Sami Samoyedic ISO 639 - 5 urj Glottolog ural1272 Geographical distribution of the Uralic languages The Uralic languages ( / jʊəˈrælɪk / ;
sometimes called Uralian languages / jʊəˈreɪliən / ) form a language family of 38 languages spoken by approximately 25 million people , predominantly in
Northern Eurasia .
</item 11>

<item 12>
Uralic languages
The Finno - Permic grouping still holds some support , though the arrangement of its subgroups is a matter of some dispute . Mordvinic is commonly seen as
particularly closely related to or part of Finno - Samic . The term Volgaic ( or Volga - Finnic ) was used to denote a branch previously believed to include
Mari , Mordvinic and a number of the extinct languages , but it is now obsolete and considered a geographic classification rather than a linguistic one . Within
Ugric , uniting Mansi with Hungarian rather than Khanty has been a competing hypothesis to Ob - Ugric . Lexical isoglosses ( edit ) Lexicostatistics has been
used in defense of the traditional family tree . A recent re-evaluation of the evidence however fails to find support for Finno - Ugric and Ugric , suggesting
four lexically distinct branches ( Finno - Permic , Hungarian , Ob - Ugric and Samoyedic ) . One alternate proposal for a family tree , with emphasis on the
development of numerals , is as follows : Uralic ( * kektä `` 2 '' ,
</item 12>

<item 13>
Uralic languages
Mutual intelligibility ( edit ) The Estonian philologist Mall Hellam proposed cognate sentences that she asserted to be mutually intelligible among the three
most widely spoken Uralic languages : Finnish , Estonian , and Hungarian : Estonian : Elav kala ujub vee all . Finnish : Elävä kala ui veden alla . Hungarian :
Eleven hal úszik a víz alatt . English : A live fish is swimming underwater . However , linguist Geoffrey Pullum reports that neither Finns nor Hungarians could
understand the other language 's version of the sentence . Comparison ( edit ) No Uralic language has exactly the idealized typological profile of the family .
</item 13>

<item 14>
Uralic languages
⟨ l ⟩ ( lj ) ) or , in Hungarian , vowel length . The Finnish letter ⟨ y ⟩ and the letter ⟨ ü ⟩ in other languages represent the high rounded vowel ( y ) ; the
letters ⟨ ä ⟩ and ⟨ ö ⟩ are the front vowels ( æ ) and ( ø ) . As is apparent from the list , Finnish is the most conservative of the Uralic languages presented
here , with nearly half the words on the list below identical to their Proto - Uralic reconstructions and most of the remainder only having minor changes , such
as the conflation of * ś into / s / , or widespread changes such as the loss of * x and alteration of * ï . Finnish has even preserved old Indo - European
borrowings relatively unchanged as well . ( An example is porsas ( `` pig '' ) , loaned from Proto - Indo - European * porḱos or pre-Proto - Indo - Iranian *
porśos , unchanged since loaning save for loss of palatalization , * ś > s . )
</item 14>

<item 15>
Uralic languages
All of these hypotheses are minority views at the present time in Uralic studies . Other comparisons ( edit ) See also : Alternative theories of the Hungarian
language relations Various unorthodox comparisons have been advanced such as Finno - Basque , Hungarian - Etruscan , and Cal - Ugrian . These are considered at
best spurious fringe - theories by specialists . See also ( edit ) Finland portal Hungary portal Languages portal Uralic peoples Finno - Ugric peoples Notes (
edit ) Jump up ^ Hammarström , Harald ; Forkel , Robert ; Haspelmath , Martin , eds. ( 2017 ) . `` Uralic '' . Glottolog 3.0 . Jena , Germany : Max Planck
Institute for the Science of Human History . Jump up ^ Simons , Gary F. ; Fenning , Charles F. `` Uralic '' . Ethnologue . SIL International . Retrieved 14
February 2018 . Jump up ^ Tommola , Hannu ( 2010 ) . `` Finnish among the Finno - Ugrian languages '' . Mood in the Languages of Europe .
</item 15>

<item 16>
Uralic languages
Obsolete or native names are displayed in italics . Finnic ( Fennic , Baltic Finnic , Balto - Finnic , Balto - Fennic ) Hungarian ( Magyar ) Khanty ( Ostyak ,
Handi , Hantõ ) Mansi ( Vogul ) Mari ( Cheremis ) Mordvinic ( Mordvin , Mordvinian ) Permic ( Permian ) Sami ( Saami , Samic , Saamic , Lappic , Lappish )
Samoyedic ( Samoyed ) There is also historical evidence of a number of extinct languages of uncertain affiliation : Merya Muromian Meshcherian ( until 16th
century ? ) Traces of Finno - Ugric substrata , especially in toponymy , in the northern part of European Russia have been proposed as evidence for even more
extinct Uralic languages . Traditional classification ( edit ) All Uralic languages are thought to have descended , through independent processes of language
change , from Proto - Uralic . The internal structure of the Uralic family has been debated since the family was first proposed .
</item 16>

<item 17>
Uralic languages
Itkonen ✓ ✓ ✓ ✓ ✓ ✓ ✗ 1926 Setälä ✓ ✓ ✓ ✓ ✓ ✓ ✗ 1962 Hajdú ✓ ✗ ✓ ✓ ✓ ✗ ✗ 1965 Collinder ✓ ✓ ✓ ✓ ✗ ✗ ✗ 1966 E. Itkonen ✓ ✓ ✓ ✓ ✓ ✓ ✓ 1968 Austerlitz ✗ ✓ ✓ ✗ ✗ ✓
✗ 1977 Voegelin & Voegelin ✓ ✓ ✓ ✓ ✓ ✓ ✓ 2002 Kulonen ✗ ✓ ✓ ✓ ✗ ✗ ✓ 2007 Lehtinen ✓ ✓ ✓ ✓ ✓ ✗ ✓ 2009 Janhunen ✓ ✗ ✗ ✓ ✓ ✗ Little explicit evidence has however
been presented in favour of Donner 's model since his original proposal , and numerous alternate schemes have been proposed . Especially in Finland , there has
been a growing tendency to reject the Finno - Ugric intermediate protolanguage . A recent competing proposal instead unites Ugric and Samoyedic in an `` East
Uralic '' group for which shared innovations can be noted .
</item 17>

<item 18>
Uralic languages
As they became better known in the early 20th century , they were found to be quite divergent , and they were assumed to have separated already early on . The
terminology adopted for this was `` Uralic '' for the entire family , `` Finno - Ugric '' for the non-Samoyedic languages ( though `` Finno - Ugric '' has , to
this day , remained in use also as a synonym for the whole family ) . Finno - Ugric and Samoyedic are listed in ISO 639 - 5 as primary branches of Uralic .
Nodes of the traditional family tree recognized in some overview sources : Year Author ( s ) Finno - Ugric Ugric Ob - Ugric Finno - Permic Finno - Volgaic Volga
- Finnic Finno - Samic 1910 Szinnyei ✓ ✓ ✓ ✓ ✓ ✗ ✓ 1921 T.I.
</item 18>

<item 19>
Uralic languages
wikipedia.org/w/index.php?title=Uralic_languages&oldid=837416046 '' Categories : Agglutinative languages Language families Uralic languages Languages of Russia
Hidden categories : CS1 maint : Extra text : authors list CS1 Hungarian - language sources ( hu ) CS1 German - language sources ( de ) CS1 Finnish - language
sources ( fi ) Articles needing additional references from July 2017 All articles needing additional references All articles with unsourced statements Articles
with unsourced statements from February 2014 Articles containing German - language text Pages using bar box without float left or float right Articles
containing Estonian - language text Articles containing Finnish - language text Articles containing Hungarian - language text Articles containing Russian -
language text Wikipedia articles with LCCN identifiers Wikipedia articles with GND identifiers Wikipedia articles with BNF identifiers Talk Contents About
Wikipedia Afrikaans Alemannisch አማርኛ Aragonés Asturianu Azərbaycanca تۆرکجه বাংলা Башҡортса Беларуская Беларуская ( тарашкевіца ) ‎
</item 19>

<item 20>
Uralic languages
Nonetheless , these relationships were not widely accepted . Hungarian intellectuals especially were not interested in the theory and preferred to assume
connections with Turkic tribes , an attitude characterized by Merritt Ruhlen as due to `` the wild unfettered Romanticism of the epoch '' . Still , in spite of
this hostile climate , the Hungarian Jesuit János Sajnovics travelled with Maximilian Hell to survey the alleged relationship between Hungarian and Sami .
Sajnovics published his results in 1770 , arguing for a relationship based on several grammatical features . In 1799 , the Hungarian Sámuel Gyarmathi published
the most complete work on Finno - Ugric to that date . Uralic languages in the Russian Empire ( Russian Census of 1897 ; the census was not held in Finland
because it was an autonomous area ) Progress resumed after a number of decades , with the first major field research expeditions on the Uralic languages spoken
in the more eastern parts of Russia .
</item 20>
=== END ITEM id=b5558976d9ff2153 ===

=== ITEM id=65a1aebd5931b075 ===
Gold sentences and facts:
Sentence 0: Chalk and Cheese was a short lived sitcom television show, featuring Michael Crawford and Robin Hawdon.
  Fact 0.0: Chalk and Cheese was a short-lived sitcom television show
  Fact 0.1: Chalk and Cheese featured Michael Crawford
  Fact 0.2: Chalk and Cheese featured Robin Hawdon
Sentence 1: Michael Patrick Smith, {'1': ", '2': ", '3': ", '4': "} (born 19 January 1942), known as Michael Crawford, is an English actor, comedian and singer.
  Fact 1.0: Michael Patrick Smith is known as Michael Crawford
  Fact 1.1: Michael Patrick Smith was born 19 January 1942
  Fact 1.2: Michael Crawford is English
  Fact 1.3: Michael Crawford is an actor
  Fact 1.4: Michael Crawford is a comedian
  Fact 1.5: Michael Crawford is a singer

Retrieved items:
<item 1>
The entries profile actors, voice performers, puppeteers, composers, writers, and animation history. Ken Barrie voiced and sang for *Postman Pat*; Roger Kitter
played Captain Bertorelli in *’Allo ’Allo!* and scored a tennis-themed chart hit. Ralph Bakshi directed influential adult animations including *Fritz the Cat*,
*Heavy Traffic*, and *Fire and Ice*, plus live-action *Cool and the Crazy*. Other profiles include Disney composer Buddy Baker; Sc
</item 1>

<item 2>
Jonathan Routh
Jonathan Routh, born John Reginald Surdeval Routh, (1927–2008) co-starred in the British version of the television show "Candid Camera" (1960–67) and co-starred
with Germaine Greer and Kenny Everett in a later attempt at a revival, "Nice Time" (1968).

 He published a number of humorous books, and also painted for many years.
</item 2>

<item 3>
John Altman (actor)
John Clarkson Stewart (born 2 March 1952), known as John Altman, is an English actor and singer, perhaps best known for playing "Nasty" Nick Cotton in the
popular BBC soap opera "EastEnders".

 He was among the show's original cast members appearing in the very first episode in February 1985 and appeared on the show on and off as a recurring
character.

 His character was killed off in the 30th anniversary episode of the show which aired in February 2015.

 Altman has also appeared in several other television series and appeared in many stage productions.

 In 2010 he became the new frontman of the band Heavy Metal Kids following the death of former frontman Gary Holton in 1985.
</item 3>

<item 4>
The collection profiles entertainers, creators, and fictional characters across film, television, music, comedy, and magic. Highlights include magician Criss
Angel’s Las Vegas shows; actors such as Michael Crawford, Matthew Perry, Josh Charles, and Glenn Quinn; comedians and creators behind *In Living Color*,
*Upright Citizens Brigade*, and *Family Guy*; and performers including Nat and Alex Wolff and MatPat. It also covers productions such as *American Pie Presents:
Band Camp* and *
</item 4>

<item 5>
Chalk and Cheese
Chalk and Cheese was a short lived sitcom television show, featuring Michael Crawford and Robin Hawdon.
</item 5>

<item 6>
Dan Clark
Daniel Gregory Clark (born 3 July 1976 in Bromley, London) is an English actor, comedian, writer, director, and singer.

 He is best known for playing Don Danbury on the BBC Three sitcom "How Not to Live Your Life", which he also wrote, co-produced, and sometimes directed.

 He has been a regular on the British comedy scene as both a sketch and stand-up comedian.
</item 6>

<item 7>
Dave Kneebone
Dave Kneebone is an American producer.

 Along with Eric Wareheim and Tim Heidecker he runs Abso Lutely Productions which produces a variety of television and films.

 His role has been described as the business chief and "straight man" at Abso Lutely.

 Kneebone has worked as a producer on a variety of television shows including "Comedy Bang!

 Bang!

", "Nathan for You", and "Tim and Eric Awesome Show, Great Job!

".

 He is also listed a producer on the feature film "Tim and Eric's Billion Dollar Movie".
</item 7>

<item 8>
Richard Cheese
Richard Cheese & Lounge Against the Machine is a cover band and comedy act, performing popular songs in a lounge/swing style, reminiscent of Frank Sinatra, Dean
Martin, and Tony Bennett.

 Lounge singer Richard Cheese is a character created and portrayed by Los Angeles-based actor/comedian Mark Jonathan Davis.
</item 8>

<item 9>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 9>

<item 10>
Roger Kitter
Roger Kitter (20 October 1949 – 3 January 2015) was an English actor best known for playing Captain Alberto Bertorelli in series 7 of the British sitcom TV
series "'Allo 'Allo!

".

 He had previously appeared weekly with Lulu throughout the 10-week run of her 1973 BBC1 series "It's Lulu".

 With Kaplan Kaye he also recorded a song "Chalk Dust – the Umpire Strikes Back" using the moniker 'The Brat'.

 Released on the Hansa label, it entered the UK Singles Chart on 10 July 1982; it reached a peak of number 19, and remained in the chart for 8 weeks.

 The song was a Top 10 hit in the Netherlands, Belgium and South Africa, and lampooned John McEnroe complaining about line calls in tennis ("The ball's in,
everyone can see that the ball's in!")

.

 He was also an impressionist, who provided the voice of Tommy Cooper in the Lego 'Kipper' advertisement.
</item 10>

<item 11>
A Cream Cracker under the Settee
"A Cream Cracker Under The Settee" is a dramatic monologue written by Alan Bennett in 1987 for television, as part of his "Talking Heads" series for the BBC.

 The series became very popular, moving onto BBC Radio, international theatre, becoming one of the best-selling audio book releases of all time and included as
part of both the A-level and GCSE English syllabus.

 It was the sixth and final episode of the first series of "Talking Heads".
</item 11>

<item 12>
Robin Chalk
Robin Chalk (born 1981) is an English actor, best known for his role as Neil Kellerman in the West End production of "Dirty Dancing" and his work on British
science-fiction film "Moon" directed by Duncan Jones.
</item 12>

<item 13>
Mark Benton
Mark Benton (born 16 November 1965) is an English actor, known for his roles as Eddie in "Early Doors", Howard in "Northern Lights" and Martin Pond in
"Barbara".

 Benton has also starred in BBC One drama, "Waterloo Road" as maths teacher, Daniel Chalk from 2011 to 2013 and again in 2014.
</item 13>

<item 14>
OC Ukeje
Okechukwu Ukeje, known as OC Ukeje is Nigerian actor, model and musician.

 He came into prominence after winning the Amstel Malta Box Office (AMBO) reality show.

 He has received several awards including Africa Movie Academy Awards, Africa Magic Viewers Choice Awards, Nollywood Movies Awards, Best of Nollywood Awards,
Nigeria Entertainment Awards and Golden Icons Academy Movie Awards.

 He has featured in several award winning films including "Two Brides and a Baby", "Hoodrush", "Alan Poza", "Confusion Na Wa" and "Half of a Yellow Sun".
</item 14>

<item 15>
Kate Berlant
Kate Berlant (born July 16, 1987) is an American stand-up comedian, actress, and writer.

 She is known for appearing on "The Meltdown with Jonah and Kumail" and starring in an episode of the Netflix original series "".

 With John Early, Berlant created the Vimeo original series "555" produced by Abso Lutely Productions.

 Her father is the artist Tony Berlant.
</item 15>

<item 16>
Ken Barrie
Leslie Hulme (9 January 1933 – 29 July 2016), known professionally as Ken Barrie, was an English voice actor and singer best known for narrating, and singing
the theme tune of the BBC television programmes "Postman Pat" and "Charlie Chalk".

 He was also responsible for providing the voices of several of the series' characters.
</item 16>

<item 17>
Matthew Perry
Matthew Langford Perry (born August 19, 1969) is a Canadian-American actor, best known for his role as Chandler Bing on the long-running NBC television sitcom
"Friends", as well as his portrayal of Ron Clark in the 2006 television movie "The Ron Clark Story".
</item 17>

<item 18>
Christopher Guest
Christopher Haden-Guest, 5th Baron Haden-Guest (born February 5, 1948), simply known as Christopher Guest, is an English-American screenwriter, composer,
musician, director, actor, and comedian who holds dual British and American citizenship.

 Guest is most widely known in Hollywood for having written, directed and starred in his series of comedy films shot in mock-documentary (mockumentary) style.

 Many scenes and character backgrounds in Guest's films are written and directed, although actors have no rehearsal time and the ensemble improvise scenes while
filming them.

 The series of films began with "This Is Spinal Tap" (directed by Rob Reiner), and continued with "Waiting for Guffman", "Best In Show", "A Mighty Wind", "For
Your Consideration", and "Mascots".
</item 18>

<item 19>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 19>

<item 20>
The entries profile actors and television productions. Tommy Knight is known for The Sarah Jane Adventures and Doctor Who; Mark Benton played Daniel Chalk in
Waterloo Road; Robin Chalk appeared in Dirty Dancing and Moon. Tamzin Outhwaite starred in EastEnders, Red Cap, Paradox, Vital Signs and Inside No. 9’s “Empty
Orchestra.” Dominic West is known for The Wire and Appropriate Adult; John Altman played Nick Cotton in EastEnders. Other entries cover children’s
</item 20>
=== END ITEM id=65a1aebd5931b075 ===

=== ITEM id=789775fdb2696de8 ===
Gold sentences and facts:
Sentence 0: Principal photography started April 26 , 1965 , at the 20th Century - Fox Studios and 20th Century - Fox Ranch , California . Other filming locations , simulating the desert , were Buttercup Valley , Arizona and Pilot Knob Mesa , California . The flying sequences were all filmed at Pilot Knob Mesa near Winterhaven , located in California 's Imperial Valley , on the western fringes of Yuma , Arizona .
  Fact 0.0: Principal photography started on April 26, 1965.
  Fact 0.1: Principal photography started at the 20th Century-Fox Studios in California.
  Fact 0.2: Principal photography started at the 20th Century-Fox Ranch in California.
  Fact 0.3: Other filming locations, which simulated the desert, were Buttercup Valley in Arizona.
  Fact 0.4: Other filming locations, which simulated the desert, were Pilot Knob Mesa in California.
  Fact 0.5: The flying sequences were all filmed at Pilot Knob Mesa.
  Fact 0.6: Pilot Knob Mesa is near Winterhaven.
  Fact 0.7: Pilot Knob Mesa is located in California's Imperial Valley.
  Fact 0.8: Pilot Knob Mesa is on the western fringes of Yuma, Arizona.

Retrieved items:
<item 1>
The Flight of the Phoenix (1965 film)
The Flight of the Phoenix ( 1965 film ) - wikipedia The Flight of the Phoenix ( 1965 film ) Jump to : navigation , search This article 's further reading may
not follow Wikipedia 's content policies or guidelines . Please improve this article by removing less relevant or redundant publications with the same point of
view ; or by incorporating the relevant publications into the body of the article through appropriate citations .
</item 1>

<item 2>
The Flight of the Phoenix (1965 film)
The R4Q - 1 was purchased from Allied Aircraft of Phoenix , Arizona . The aerial camera platform was a B - 25J Mitchell , N1042B , which was also used in the
1970 film Catch - 22 . The flying sequences were flown by Paul Mantz , co-owner of the Tallmantz Aviation , filling in for his partner Frank Tallman , who had
injured his leg . A famous racing / stunt / movie pilot and collector of warplanes , Paul Mantz was flying the Tallmantz Phoenix P - 1 , the machine that was ``
made of the wreckage '' , in front of the cameras on the morning of July 8 , 1965 . He was performing touch - and - go landings , and on one touchdown the
fuselage buckled . The movie model broke apart and cartwheeled , killing Mantz and seriously injuring stuntman Bobby Rose on board .
</item 2>

<item 3>
The Flight of the Phoenix (1965 film)
Bosley Crowther of the New York Times dismissed it as `` grim and implausible '' , while Variety praised the film as an `` often - fascinating and superlative
piece of filmmaking highlighted by standout performances and touches that show producer - director at his best . '' Awards ( edit ) The Flight of the Phoenix
was nominated for two Academy Awards : Ian Bannen for Supporting Actor and Michael Luciano for Film Editing . See also ( edit ) Flight of the Phoenix ( 2004
film ) , a re-make of this film Lady Be Good ( aircraft ) List of American films of 1965 List of film accidents Survival film , about the film genre , with a
list of related films Tragedy at Kufra References ( edit ) ^ Jump up to : Solomon , Aubrey ( 2002 ) . Twentieth Century Fox : A Corporate and Financial History
( 1st ed . ) . Lanham , Maryland : Scarecrow . ISBN 9780810842441 . Jump up ^ Silver , Alain ; Ursini , James ( 1995 ) . Whatever Happened to Robert Aldrich ?
</item 3>

<item 4>
The Flight of the Phoenix (1965 film)
( January 2017 ) ( Learn how and when to remove this template message ) The Flight of the Phoenix 1965 theatrical release poster Directed by Robert Aldrich
Produced by Robert Aldrich Written by Lukas Heller Based on The Flight of the Phoenix by Elleston Trevor Starring James Stewart Richard Attenborough Hardy
Krüger Peter Finch Ernest Borgnine Ian Bannen Music by Frank De Vol Cinematography Joseph Biroc Edited by Michael Luciano Production company The Associates and
Aldrich Distributed by 20th Century Fox Release date December 15 , 1965 ( 1965 - 12 - 15 ) Running time 142 minutes Country United States Language English
Budget $5,355,000 or $3.8 million Box office $3 million ( US / Canada rentals ) 311,136 admissions ( France ) The Flight of the Phoenix is a 1965 American drama
film starring James Stewart , produced and directed by Robert Aldrich , and based on the 1964 novel The Flight of the Phoenix by Elleston Trevor .
</item 4>

<item 5>
The Flight of the Phoenix (1965 film)
The flying sequences were all filmed at Pilot Knob Mesa near Winterhaven , located in California 's Imperial Valley , on the western fringes of Yuma , Arizona .
Aircraft used ( edit ) The Phoenix `` static '' model as seen in the film In 2005 , Hollywood aviation historian Simon Beck identified the aircraft used in the
film : Fairchild C - 82A Packet , N6887C -- flying shots . Fairchild C - 82A Packet , N4833V -- outdoor location wreck . Fairchild C - 82A Packet , N53228 --
indoor studio wreck . Fairchild R4Q - 1 Flying Boxcar ( the USMC C - 119C variant ) , BuNo. 126580 -- non-flying Phoenix prop . Tallmantz Phoenix P - 1 , N93082
-- flying Phoenix aircraft . North American O - 47 A , N4725V -- second flying Phoenix . The C - 82As were from Steward - Davies Inc. at Long Beach , California
, while the O - 47A came from the Planes of Fame air museum in California .
</item 5>

<item 6>
The Flight of the Phoenix (1965 film)
org/w/index.php?title=The_Flight_of_the_Phoenix_(1965_film)&oldid=832173551 '' Categories : English - language films 20th Century Fox films 1965 films 1960s
disaster films 1960s drama films American adventure drama films American aviation films American disaster films American films Films scored by Frank De Vol
Films about aviation accidents or incidents Films based on British novels Films directed by Robert Aldrich Films set in deserts Films set in Libya Films set on
airplanes Films shot in Arizona Films shot in California American survival films Hidden categories : Wikipedia spam cleanup from January 2017 Wikipedia further
reading cleanup Pages using div col with deprecated parameters Articles needing additional references from January 2017 All articles needing additional
references Talk Contents About Wikipedia Català Deutsch Español Euskara Français Italiano Lëtzebuergesch Bahasa Melayu Nederlands 日本 語 Norsk Plattdüütsch Polski
Português Русский Srpskohrvatski / српскохрватски Svenska 8 more Edit links This page was last edited on 24 March 2018 ,
</item 6>

<item 7>
The Flight of the Phoenix (1965 film)
Cast ( edit ) James Stewart as Capt . Frank Towns Richard Attenborough as Lew Moran Hardy Krüger as Heinrich Dorfmann Peter Finch as Capt . Harris Ernest
Borgnine as Trucker Cobb Ian Bannen as `` Ratbags '' Crow Ronald Fraser as Sgt . Watson Christian Marquand as Dr. Renaud Dan Duryea as Standish George Kennedy
as Mike Bellamy Gabriele Tinti as Gabriel Alex Montoya as Carlos Peter Bravos as Tasso William Aldrich as Bill Barrie Chase as Farida Stanley Ralph Ross as Arab
singer ( voice ; uncredited ) Production ( edit ) This section needs additional citations for verification . Please help improve this article by adding
citations to reliable sources . Unsourced material may be challenged and removed . ( January 2017 ) ( Learn how and when to remove this template message )
Locations ( edit ) Principal photography started April 26 , 1965 , at the 20th Century - Fox Studios and 20th Century - Fox Ranch , California . Other filming
locations , simulating the desert , were Buttercup Valley , Arizona and Pilot Knob Mesa , California .
</item 7>

<item 8>
The Flight of the Phoenix (1965 film)
Dorfmann claims that the principles are exactly the same , and that in many aspects models require much more exacting designs and can be less forgiving than
full - size aircraft , but Towns and Moran are horrified at the idea of flying a plane made by a man who works with `` toys '' . Without any other choice ,
however , they decide to forge ahead with the plan . Just as the water supplies are exhausted , the Phoenix is completed . Only seven starter cartridges are
available for the engine , and the first four startup attempts are unsuccessful . Towns decides to fire the fifth cartridge with the ignition off , to clear the
engine 's cylinders , which he does over Dorfmann 's strenuous objection . The next startup is successful . The men pull the Phoenix to a nearby hilltop and
climb onto the wings . When Towns guns the engine , the Phoenix slides down the hill and along a lake bed before taking off . After landing at an oasis with a
manned oil rig , the men celebrate and Towns and Dorfmann are reconciled . Cast ( edit ) James Stewart as Capt .
</item 8>

<item 9>
The Flight of the Phoenix (1965 film)
Although principal photography was completed on August 13 , 1965 , in order to complete filming , a North American O - 47 A ( N4725V ) from the Planes of Fame
Air Museum in Chino , California was modified and used as a flying Phoenix stand - in . With the canopy removed , a set of skids attached to the main landing
gear as well as ventral fin added to the tail , it sufficed as more - or-less a visual lookalike . Filming using the O - 47A was completed in October / November
1965 . It appears in the last flying scenes , painted to look like the earlier Phoenix P - 1 . The final production utilized a mix of footage that included the
O - 47A , the `` cobbled - together '' Phoenix and Phoenix P - 1 . The final credit on the screen was , `` It should be remembered ... that Paul Mantz , a fine
man and a brilliant flyer gave his life in the making of this film ... '' Reception ( edit ) The film opened in selected theaters on December 15 , 1965 , with a
full release in 1966 .
</item 9>

<item 10>
The Flight of the Phoenix (1965 film)
Harris and Carlos attempt to walk to an oasis . Carlos leaves his monkey behind with the men . Harris and Towns refuse to let Cobb go along , but Cobb defiantly
follows and dies . Days later , Harris returns to the crash site alone and barely alive . Meanwhile , Dorfmann has been working on a radical idea : He believes
they can build a new aircraft from the wreckage . The C - 82 has twin booms extending rearwards from each engine and connected by the horizontal stabilizer .
Dorfmann 's plan is to attach the outer sections of the both wings to the left engine and left boom , discarding the center fuselage and both inner wing
sections of the aircraft . The passengers will ride on top of the wings . Harris and Moran believe he is either joking or delusional . The argument is
complicated by a personality clash between Towns , a proud old traditionalist aviator , and Dorfmann , an equally proud young technician . Moran struggles to
keep the peace .
</item 10>
=== END ITEM id=789775fdb2696de8 ===
