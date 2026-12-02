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

=== ITEM id=c4a7a4f946a0f350 ===
Gold sentences and facts:
Sentence 0: For thousands of years , seawater pearls were retrieved by divers in the Indian Ocean in areas such as the Persian Gulf , the Red Sea and the Gulf of Mannar . Evidence also suggest a prehistoric origin to pearl diving in these regions . Starting in the Han Dynasty ( 206 BC -- 220 AD ) , the Chinese hunted extensively for seawater pearls in the South China Sea . In the 14th - century Arabian Sea , the traveller Ibn Battuta provided the earliest known description of pearl diving by means of attaching a cord to the diver 's waist .
  Fact 0.0: For thousands of years, seawater pearls were retrieved by divers in the Indian Ocean.
  Fact 0.1: Seawater pearls were retrieved by divers in the Persian Gulf.
  Fact 0.2: Seawater pearls were retrieved by divers in the Red Sea.
  Fact 0.3: Seawater pearls were retrieved by divers in the Gulf of Mannar.
  Fact 0.4: Evidence suggests a prehistoric origin to pearl diving in the Persian Gulf, the Red Sea and the Gulf of Mannar.
  Fact 0.5: Starting in the Han Dynasty (206 BC to 220 AD), the Chinese hunted extensively for seawater pearls in the South China Sea.
  Fact 0.6: In the 14th-century Arabian Sea, the traveller Ibn Battuta provided the earliest known description of pearl diving.
  Fact 0.7: Ibn Battuta's description of pearl diving involved attaching a cord to the diver's waist.

Retrieved items:
<item 1>
Pearl
The reason was that every king had to say 104 prayers every morning and every evening . At least until the beginning of the 20th century it was a Hindu custom
to present a completely new , undrilled pearl and pierce it during the wedding ceremony . The Pearl , which can be transliterated to `` Moti '' , a type of ``
Mani '' from Sanskrit , is also associated with many Hindu deities , the most famous being the Kaustubha that Lord Vishnu wears on his chest . Hebrew scriptures
( edit ) According to Rebbenu Bachya , the word Yahalom in the verse Exodus 28 : 18 means `` pearl '' and was the stone on the Hoshen representing the tribe of
Zebulun . This is generally disputed among scholars , particularly since the word in question in most manuscripts is actually Yasepheh -- the word from which
jasper derives ; scholars think that refers to green jasper ( the rarest and most prized form in early times ) rather than red jasper ( the most common form ) .
</item 1>

<item 2>
Pearl
Archived ( PDF ) from the original on September 30 , 2013 . Jump up ^ Concha Nacar The Sea of Cortez Pearl Blog Archived February 25 , 2014 , at the Wayback
Machine ... Perlas.com.mx ( 2010 - 11 - 22 ) . Retrieved on 2015 - 10 - 14 . Jump up ^ `` CIBJO ' Pearl Book ' '' ( PDF ) . Archived ( PDF ) from the original
on July 23 , 2011 . Retrieved July 30 , 2010 . Jump up ^ `` GIA ' Gems & Gemology ' magazine news archive '' . Gia.edu . Archived from the original on January
13 , 2009 . Retrieved July 30 , 2010 . Jump up ^ `` Fisherman hands in giant pearl he kept under the bed for 10 years '' . The Guardian . Archived from the
original on August 24 , 2016 . Retrieved August 25 , 2016 . Jump up ^ Senaveratna , John M ( 1930 ) .
</item 2>

<item 3>
Pearl
August 13 , 2013 . Archived from the original on February 21 , 2014 . Jump up ^ Kunz , George F. ; Stevenson , Charles ( 1908 ) . The book of the pearl . New
York : The Century Co. p. 412 . Archived from the original on May 14 , 2016 . Jump up ^ Kunz , George F. ; Stevenson , Charles ( 1908 ) . The book of the pearl
. New York : The Century Co. p. 350 . Archived from the original on May 14 , 2016 . External links ( edit ) Wikimedia Commons has media related to : Pearl (
category ) Wikisource has the text of the 1921 Collier 's Encyclopedia article Pearl . The History of Pearls . PBS Pearl History Special . Recover the major
pearl produce country by aquaculture in UAE ( Japanese page with English narration ) Jewellery Forms Anklet Barrette Belt buckle Belly chain Bindi Bolo tie
Bracelet Brooch Chatelaine Collar pin Crown Cufflink Earring Ferronnière Lapel pin Necklace Pectoral Pendant Ring Tiara Tie
</item 3>

<item 4>
Pearl
The Pearl of Great Price is a book of scripture in The Church of Jesus Christ of Latter - day Saints ( LDS Church ) and some other Latter Day Saint
denominations . See also ( edit ) Amber Ammolite -- another organic gemstone formed primarily of fossil aragonite mollusk shells Bahrain Pearling Trail , a
UNESCO World Heritage Site in Muharraq , Bahrain Broome , Western Australia , a pearling town Cave pearl La Pelegrina pearl La Peregrina pearl Les pêcheurs de
perles , The Pearl Fishers , an opera by Georges Bizet Mary Tudor pearl Oriental Pride Pearl Maxima , one of the largest nacreous pearls ever found Pearl of Lao
Tzu Pearl of Puerto , largest pearl in the world Pearl powder , used in Traditional Chinese Medicine Precious coral References ( edit ) ^ Jump up to : Schumann
, Walter ( 2001 ) . Gemstones of the World . Robert Hale . p. 230 . ISBN 0 - 7198 - 0301 - 2 . Jump up ^ Lazzarelli , Herve Nicolas ( 2010 ) . Blue Chart Gem
Identification . p. 8 .
</item 4>

<item 5>
Pearl
Nacreous pearls , the best - known and most commercially significant , are primarily produced by two groups of molluskan bivalves or clams . A nacreous pearl is
made from layers of nacre , by the same living process as is used in the secretion of the mother of pearl which lines the shell . Natural ( or wild ) pearls ,
formed without human intervention , are very rare . Many hundreds of pearl oysters or mussels must be gathered and opened , and thus killed , to find even one
wild pearl ; for many centuries , this was the only way pearls were obtained , and why pearls fetched such extraordinary prices in the past . Cultured pearls
are formed in pearl farms , using human intervention as well as natural processes . One family of nacreous pearl bivalves -- the pearl oyster -- lives in the
sea , while the other -- a very different group of bivalves -- lives in freshwater ; these are the river mussels such as the freshwater pearl mussel . Saltwater
pearls can grow in several species of marine pearl oysters in the family Pteriidae .
</item 5>

<item 6>
Pearl
Freshwater and saltwater pearls ( edit ) Freshwater and saltwater pearls may sometimes look quite similar , but they come from different sources . Freshwater
pearls form in various species of freshwater mussels , family Unionidae , which live in lakes , rivers , ponds and other bodies of fresh water . These
freshwater pearl mussels occur not only in hotter climates , but also in colder more temperate areas such as Scotland ( where they are protected under law ) .
Most freshwater cultured pearls sold today come from China . Saltwater pearls grow within pearl oysters , family Pteriidae , which live in oceans . Saltwater
pearl oysters are usually cultivated in protected lagoons or volcanic atolls . Creation ( edit ) Diagram comparing a cross-section of a cultured pearl , upper ,
with a natural pearl , lower Pearls are formed inside the shell of certain mollusks as a defense mechanism against a potentially threatening irritant such as a
parasite inside the shell , or an attack from outside that injures the mantle tissue . The mollusk creates a pearl sac to seal off the irritation .
</item 6>

<item 7>
Pearl
Prized for their exquisitely beautiful ' orient ' or lustre , South Sea pearls are now farmed in various parts of the world where the Pinctada maxima oysters
can be found , with the finest South Sea pearls being produced by Paspaley along the remote coastline of North - Western Australia . White and silver colored
South Sea pearls tend to come from the Broome area of Australia , while golden colored ones are more prevalent in the Philippines and Indonesia . A farm in the
Gulf of California , Mexico , is culturing pearls from the black lipped Pinctada mazatlanica oysters and the rainbow lipped Pteria sterna oysters . Also called
Concha Nácar , the pearls from these rainbow lipped oysters fluoresce red under ultraviolet light . From other species ( edit ) A shell of the Indian volute ,
Melo melo , surrounded by a number of pearls from this species Conch pearl pendant Biologically speaking , under the right set of circumstances , almost any
shelled mollusk can produce some kind of pearl . However , most of these molluskan pearls have no luster or iridescence .
</item 7>

<item 8>
Pearl
While white , and more recently black , saltwater pearls are by far the most popular , other color tints can be found on pearls from the oceans . Pink , blue ,
champagne , green , black and even purple saltwater pearls can be encountered , but to collect enough of these rare colors to form a complete string of the same
size and same shade can take years . Religious references ( edit ) This section needs additional citations for verification . Please help improve this article
by adding citations to reliable sources . Unsourced material may be challenged and removed . ( March 2018 ) ( Learn how and when to remove this template message
) Hindu scriptures ( edit ) The Hindu tradition describes the sacred Nine Pearls which were first documented in the Garuda Purana , one of the books of the
Hindu mythology . Ayurveda contains references to pearl powder as a stimulant of digestion and to treat mental ailments . According to Marco Polo , the kings of
Malabar wore a necklace of 104 rubies and pearls which was given from one generation of kings to the next . The reason was that every king had to say 104
prayers every morning and every evening .
</item 8>

<item 9>
Pearl
Australia also has one of the world 's last remaining fleets of pearl diving ships . Australian pearl divers dive for south sea pearl oysters to be used in the
cultured south sea pearl industry . The catch of pearl oysters is similar to the numbers of oysters taken during the natural pearl days . Hence significant
numbers of natural pearls are still found in the Australian Indian Ocean waters from wild oysters . X-ray examination is required to positively verify natural
pearls found today . Types of cultured pearls ( edit ) A blister pearl , a half - sphere , formed flush against the shell of the pearl oyster . Keshi pearls ,
although they often occur by chance , are not considered natural . They are a byproduct of the culturing process , and hence do not happen without human
intervention . They are quite small , typically only a few millimeters . Keshi pearls are produced by many different types of marine mollusks and freshwater
mussels in China . Keshi pearls are actually a mistake in the cultured pearl seeding process . In seeding the cultured pearl , a piece of mantle muscle from a
sacrificed oyster is placed with a bead of mother of pearl within the oyster .
</item 9>

<item 10>
Pearl
Pearl - Wikipedia Pearl Jump to : navigation , search For other uses , see Pearl ( disambiguation ) . Pearl Various pearls General Carbonate mineral , protein
Formula ( repeating unit ) Calcium carbonate , CaCO Conchiolin Strunz classification 05. AB Crystal system Orthorhombic Identification Color white , pink ,
silver , cream , brown , green , blue , black , yellow , orange , gold , purple , iridescent Cleavage None Fracture Uneven Mohs scale hardness 2.5 -- 4.5 Streak
white Specific gravity 2.60 -- 2.85 Refractive index Common pearl : 1.52 - 1.66 Black pearl : 1.53 - 1.69 Birefringence 0.156 Pleochroism Absent Dispersion None
Ultraviolet fluorescence White pearls : light blue to light yellow ; Yellow and golden pearls : yellow - green , greenish brown to dark brown ; Black pearls :
commonly pink to orange - red Georgian seed pearl gold ring A pearl is a hard glistening object produced within the soft tissue ( specifically the mantle ) of a
living shelled mollusk or another animal , such as a conulariid .
</item 10>

<item 11>
Pearl
Journal of the Marine Biological Association of India . 15 : 1 -- 19 . Archived ( PDF ) from the original on July 18 , 2011 . Jump up ^ Arnold Wright ( 1999 ) .
Twentieth century impressions of Ceylon : its history , people , commerce , industries , and resources . p. 227 . ISBN 81 - 206 - 1335 - X . Archived from the
original on January 18 , 2017 . Jump up ^ James Hornell ( 2009 ) . The Indian Pearl Fisheries of the Gulf of Manar and Palk Bay . BiblioBazaar . p. 6 . ISBN 1 -
110 - 87096 - 5 . Archived from the original on January 18 , 2017 . Jump up ^ De Silva , K.M. ( 1995 ) . Volume 2 of History of Ceylon , History of Ceylon :
History of Sri Lanka . Peradeniya : Ceylon University Press . p. 56 . ISBN 955 - 589 - 004 - 8 .
</item 11>

<item 12>
Pearl
Jump up ^ Senaveratna , John M ( 1930 ) . The story of the Sinhalese : From the most ancient times up to the end of `` The Mahavasna '' , or great dynasty ;
Vijaya to Maha Sena ( B.C. 543 to A.D. 302 ) . W.M.A. Wahid . pp. 16 -- 9 , 46,130,144 -- 8,161 -- 3,213 . ASIN B000874SS0 . ISBN 9788120612716 . Archived from
the original on December 20 , 2017 . Jump up ^ Kunz , George F. ; Stevenson , Charles ( 1908 ) . The book of the pearl . New York : The Century Co. p. 2 .
Archived from the original on May 14 , 2016 . Jump up ^ R. Raghu Prasad and P.V. Ramachandran Nair ( 1973 ) . `` India and the Indian Ocean Fisheries '' ( PDF )
. Journal of the Marine Biological Association of India .
</item 12>

<item 13>
Pearl
It also records that eight varieties of pearls accompanied Prince Vijaya 's embassy to the Pandyan king as well as king Devanampiya Tissa 's embassy to Emperor
Ashoka . Pliny the Elder ( 23 -- 79AD ) praised the pearl fishery of the Gulf as most productive in the world . For thousands of years , seawater pearls were
retrieved by divers in the Indian Ocean in areas such as the Persian Gulf , the Red Sea and the Gulf of Mannar . Evidence also suggest a prehistoric origin to
pearl diving in these regions . Starting in the Han Dynasty ( 206 BC -- 220 AD ) , the Chinese hunted extensively for seawater pearls in the South China Sea .
In the 14th - century Arabian Sea , the traveller Ibn Battuta provided the earliest known description of pearl diving by means of attaching a cord to the diver
's waist . Catching of pearls , Bern Physiologus ( 9th century ) When Spanish conquistadors arrived in the Western Hemisphere , they discovered that around the
islands of Cubagua and Margarita , some 200 km north of the Venezuelan coast , was an extensive pearl bed ( a bed of pearl oysters ) .
</item 13>

<item 14>
Pearl
They are , for the most part , freshwater pearls from mussels . Pearling was banned in the U.K. in 1998 due to the endangered status of river mussels .
Discovery and publicity about the sale for a substantial sum of the Abernethy pearl in the River Tay had resulted in heavy exploitation of mussel colonies
during the 1970s and 80s by weekend warriors . When it was permitted it was carried on mainly by Scottish Travellers who found pearls varied from river to river
with the River Oykel in the Highlands being noted for the finest rose - pink pearls . There are two firms in Scotland that are licensed to sell pre-1998
freshwater pearls . Pearl farming ( edit ) A pearl being extracted from an akoya pearl oyster . See also : Oyster farming Today , the cultured pearls on the
market can be divided into two categories . The first category covers the beaded cultured pearls , including Akoya , South Sea and Tahiti . These pearls are
gonad grown , and usually one pearl is grown at a time . This limits the number of pearls at a harvest period .
</item 14>

<item 15>
Pearl
Cultured Pearls were sold in cans for the export market . These were packed in Japan by the I.C.P. Canning Factory ( International Pearl Company L.T.D. ) in
Nagasaki Pref . Japan . Timeline of pearl production ( edit ) Mitsubishi commenced pearl culture with the South Sea pearl oyster in 1916 , as soon as the
technology patent was commercialized . By 1931 this project was showing signs of success , but was upset by the death of Tatsuhei Mise . Although the project
was recommenced after Tatsuhei 's death , the project was discontinued at the beginning of WWII before significant productions of pearls were achieved . After
WWII , new south sea pearl projects were commenced in the early 1950s at Kuri Bay and Port Essington in Australia , and Burma . Japanese companies were involved
in all projects using technicians from the original Mitsubishi South Sea pre-war projects . Kuri Bay is now the location of one of the largest and most well -
known pearl farms owned by Paspaley , the biggest producer of South Sea pearls in the world . In 2010 , China overtook Japan in akoya pearl production .
</item 15>

<item 16>
Pearl
p. 56 . ISBN 955 - 589 - 004 - 8 . Archived from the original on October 1 , 2016 . ^ Jump up to : `` History of the Discovery and Appreciation of Pearls - the
Organic Gem Perfected by Nature '' . internetstones.com . Archived from the original on December 6 , 2015 . Retrieved January 31 , 2016 . ^ Jump up to : ROBERT
CARTER ( 2005 ) . `` THE HISTORY AND PREHISTORY OF PEARLING IN THE PERSIAN GULF '' ( PDF ) . Archived ( PDF ) from the original on May 13 , 2016 . Retrieved
January 31 , 2016 . Jump up ^ Garcilasso , `` Historie des Incas , Rois du Perou , '' Amsterdam , 1704 , Vol. II , P. 352 .
</item 16>

<item 17>
Pearl
In 2010 , China overtook Japan in akoya pearl production . Japan has all but ceased its production of akoya pearls smaller than 8 mm . Japan maintains its
status as a pearl processing center , however , and imports the majority of Chinese akoya pearl production . These pearls are then processed ( often simply
matched and sorted ) , relabeled as product of Japan , and exported . In the past two decades , cultured pearls have been produced using larger oysters in the
south Pacific and Indian Ocean . The largest pearl oyster is the Pinctada maxima , which is roughly the size of a dinner plate . South Sea pearls are
characterized by their large size and warm luster . Sizes up to 14 mm in diameter are not uncommon . In 2013 , Indonesia Pearl supplied 43 percent of South Sea
Pearls international market . The other significant producers are Australia , Philippines , Myanmar and Malaysia . Freshwater pearl farming ( edit ) In 1914 ,
pearl farmers began growing cultured freshwater pearls using the pearl mussels native to Lake Biwa . This lake , the largest and most ancient in Japan , lies
near the city of Kyoto .
</item 17>

<item 18>
Pearl
1 British Isles 7.2 Pearl farming 8 Timeline of pearl production 9 Freshwater pearl farming 10 Momme weight 11 In jewelry 11.1 Gallery 11.2 Shapes 11.3 Lengths
of pearl necklaces 11.4 Colors 12 Religious references 12.1 Hindu scriptures 12.2 Hebrew scriptures 12.3 New Testament scriptures 12.4 Islamic scriptures 12.5
Additional references 13 See also 14 References 15 External links Etymology ( edit ) The English word pearl comes from the French perle , originally from the
Latin perna meaning leg , after the ham - or mutton leg - shaped bivalve . Definition ( edit ) A black pearl and a shell of the black - lipped pearl oyster .
The iridescent colors originate from nacre layers . All shelled mollusks can , by natural processes , produce some kind of `` pearl '' when an irritating
microscopic object becomes trapped within its mantle folds , but the great majority of these `` pearls '' are not valued as gemstones .
</item 18>

<item 19>
Pearl
It is a naturally occurring , non-nacreous , calcareous concretion ( pearl ) from a giant clam . Because it did not grow in a pearl oyster it is not pearly ;
instead the surface is glossy like porcelain . Other pearls from giant clams are known to exist , but this is a particularly large one weighing 14 lb ( 6.4 kg )
. The largest known pearl ( also from a giant clam ) was found in the Philippines as well by a fisherman from Puerto Princesa , Palawan Island . The enormous
pearl is 30 cm wide ( 1 ft ) , 67 cm long ( 2.2 ft ) and weighs 75 lb ( 34 kg ) . History ( edit ) Pearl hunting ( edit ) Main article : Pearl hunting A 14th -
century piece of clothing used by Kuwaiti divers searching for pearls in the Persian Gulf The ancient chronicle Mahavamsa mentions of the thriving pearl
industry in the port of Oruwella in the Gulf of Mannar in Sri Lanka .
</item 19>

<item 20>
Pearl
Pearls of abalone , or pāua , are mabe pearls , or blister pearls , unique to New Zealand waters and are commonly referred to as ' blue pearls ' . They are
admired for their incredible luster and naturally bright vibrant colors that are often compared to opal . Another example is the conch pearl ( sometimes
referred to simply as the ' pink pearl ' ) , which is found very rarely growing between the mantle and the shell of the queen conch or pink conch , Strombus
gigas , a large sea snail or marine gastropod from the Caribbean Sea . These pearls , which are often pink in color , are a by - product of the conch fishing
industry , and the best of them display a shimmering optical effect related to chatoyance known as ' flame structure ' . Somewhat similar gastropod pearls ,
this time more orange in hue , are ( again very rarely ) found in the horse conch Pleuroploca gigantea . The second largest pearl known was found in the
Philippines in 1934 and is known as the Pearl of Lao Tzu .
</item 20>
=== END ITEM id=c4a7a4f946a0f350 ===

=== ITEM id=8a7ca7497e37f967 ===
Gold sentences and facts:
Sentence 0:  Upon Victoria's death, the British throne passed to her eldest son Edward VII, a member of the House of Saxe-Coburg and Gotha through his father.
  Fact 0.0: Victoria died.
  Fact 0.1: The British throne passed to Victoria's eldest son Edward VII upon her death.
  Fact 0.2: Edward VII was a member of the House of Saxe-Coburg and Gotha through his father.
Sentence 1: The House of Saxe-Coburg and Gotha ( ; German: "") is a German dynasty that ruled the duchy of Saxe-Coburg and Gotha, which was one of the Ernestine duchies.
  Fact 1.0: The House of Saxe-Coburg and Gotha is a German dynasty.
  Fact 1.1: The House of Saxe-Coburg and Gotha ruled the duchy of Saxe-Coburg and Gotha.
  Fact 1.2: The duchy of Saxe-Coburg and Gotha was one of the Ernestine duchies.

Retrieved items:
<item 1>
Prince Hridayendra of Nepal
Prince Hridayendra Bir Bikram Shah Dev of Nepal (Nepali: हृदयेन्द्र शाह )(born 30 July 2002) was a member of the Nepalese Royal Family (now abolished) and was
the second in line to the then Nepal's royal throne.

 The monarchy was officially abolished on 28 May 2008.

 Until the abolition of the monarchy he was known in Nepal by the title Nava Yuvaraj.
</item 1>

<item 2>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion.

 Under common law, the Crown is inherited by a sovereign's children or by a childless sovereign's nearest collateral line.

 The Bill of Rights 1689 and the Act of Settlement 1701, restrict succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that
are in "communion with the Church of England".

 Spouses of Roman Catholics were disqualified from 1689 until the law was amended in 2015.

 Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 2>

<item 3>
House of Oldenburg
The House of Oldenburg is a European dynasty of North German origin.

 It is one of Europe's most influential royal houses, with branches that rule or have ruled in Denmark, Iceland, Greece, Norway, Russia, Sweden, Schleswig,
Holstein, and Oldenburg.

 The current Queen of Denmark and King of Norway, the former King of Greece, the consorts of Greece and the United Kingdom, as well as the first twelve names in
the line of succession to the British throne, are all patrilineal members of the Glücksburg branch of this house.
</item 3>

<item 4>
Harald II ruled Denmark (1014–18), succeeding father Sweyn Forkbeard while brother Cnut conquered England; Cnut succeeded him. Christopher I (1252–59), son of
Valdemar II, succeeded Abel. Epirus’s Ptolemy briefly ruled after Pyrrhus II, dying on campaign (or assassinated); niece Deidamia followed. Chu’s King Kang
(559–545 BC) fought Jin and Wu; son Jia’ao succeeded
</item 4>

<item 5>
List of consorts of Tuscany
The Grand Duchy of Tuscany was founded in 1569.

 It succeeded the Duchy of Florence.

 The grand duchy was initially ruled by the House of Medici, until their extinction in 1737.

 The grand duchy passed to the House of Lorraine, and then, to its cadet branch, the House of Habsburg-Lorraine.

 The House of Habsburg Lorraine ruled Tuscany from 1765–1801, and then 1814–1859.
</item 5>

<item 6>
The entries cover British and Irish figures, families, and titles: Edmund Bartley-Denniss, barrister, Conservative MP, Freemason, and cycling pioneer; several
Mortimers and their royal claims, marriages, and fortunes; the 1405 Tripartite Indenture dividing England and Wales; and Lady Elizabeth Percy. They also trace
Richard Sherman and Miles Barne’s parliamentary careers, peerages including Plunket, Norbury, Cardross, Cowper, and Galway, North
</item 6>

<item 7>
Principality of Calenberg
The Principality of Calenberg was a dynastic division of the Welf duchy of Brunswick-Lüneburg established in 1432.

 Calenberg was ruled by the House of Hanover from 1635 onwards; the princes received the ninth electoral dignity of the Holy Roman Empire in 1692.

 Their territory became the nucleus of the Electorate of Hanover, ruled in personal union with the Kingdom of Great Britain from 1714 onwards.

 The principality received its name from Calenberg Castle, a residence of the Brunswick dukes.
</item 7>

<item 8>
HMS Prince of Wales (R09)
HMS "Prince of Wales" is the second "Queen Elizabeth"-class aircraft carrier under construction for the Royal Navy, with plans for active service from 2020.

 She is the seventh Royal Navy ship to have the name HMS "Prince of Wales".

 Construction of the ship began in 2011 at Rosyth Dockyard and in April 2016, was said to be around 80% structurally complete.
</item 8>

<item 9>
House of Hanover
The House of Hanover (or the Hanoverians ; German: "Haus Hannover" ) is a German royal dynasty that ruled the Electorate and then the Kingdom of Hanover, and
that also provided monarchs of Great Britain and Ireland from 1714 and ruled the United Kingdom until the death of Queen Victoria in 1901.

 Upon Victoria's death, the British throne passed to her eldest son Edward VII, a member of the House of Saxe-Coburg and Gotha through his father.
</item 9>

<item 10>
Duke of Bedford
He regained the earldom in 1485 when his nephew Henry VII came to the throne and was elevated to the dukedom the same year.

 He had no legitimate children and the titles became extinct on his death in 1495.
</item 10>

<item 11>
West Indies Federation
The territories that would have become part of the Federation eventually became the nine contemporary sovereign states of Antigua and Barbuda, Barbados,
Dominica, Grenada, Jamaica, Saint Kitts and Nevis, Saint Lucia, Saint Vincent and the Grenadines, and Trinidad and Tobago; with Anguilla, Montserrat, the Cayman
Islands, and Turks and Caicos Islands becoming British overseas territories.

 British Guiana (Guyana) and British Honduras (Belize) held observer status within the West Indies Federation.
</item 11>

<item 12>
Prince Christian of Hanover (born 1985)
Prince Christian of Hanover (Christian Heinrich Clemens Paul Frank Peter Welf Wilhelm-Ernst Friedrich Franz Prince of Hanover, Duke of Brunswick and Lüneburg;
born 1 June 1985) is the younger son of Ernst August, Prince of Hanover, and his first wife Chantal Hochuli.

 He is the second in the line of succession to the former Hanoverian throne, after his elder brother Prince Ernst August.

 As a descendant of George III of the United Kingdom, Christian is also in the line of succession to the British throne.
</item 12>

<item 13>
Canada under British rule
Although confederation in 1867 led to an enlarged Dominion with increased autonomy over domestic affairs, Canada still remained a colony within the British
Empire and was thus subordinate to the British Parliament until the enactment of the Statute of Westminster in 1931.

 This statute recognized Canada as an independent peer coequal with the United Kingdom, and thus provided the Parliament of Canada with legislative sovereignty
over all federal matters except the power to change the constitutional laws of Canada which remained under the purview of the Parliament of the United Kingdom.

 Canada's final vestige of legal dependence on the United Kingdom was terminated in 1982 with the enactment of the Canada Act, subsequently providing Canada
with full legal sovereignty completely independent of the United Kingdom.
</item 13>

<item 14>
Line of succession to the former Romanian throne
The succession order to the throne of the Romanian monarchy, abolished since 1947, was regulated by the monarchical constitution of 1923 and the 1884 Law of the
Romanian Royal House Rules enacted pursuant to the 1866 Constitution of Romania which had confirmed the enthronement of Prince Karl (Carol) of
Hohenzollern-Sigmaringen.

 The defunct 1923 Constitution stipulated Salic law, according to which the throne was hereditary in King Carol I's legitimate descent and, if his male issue
failed, in the descent of his brothers of the Sigmaringen princely branch of the House of Hohenzollern, according to agnatic primogeniture and to the perpetual
exclusion of females and their descendants.

 The last monarch to reign in Romania was King Michael I, who was born in 1921, abdicated his throne on 30 December 1947 under coercion, and went into exile in
Switzerland.
</item 14>

<item 15>
The entries survey monarchs, dynasties, and succession systems. Hawaiʻi’s Kalākaua, its last king, revived public hula and Hawaiian culture. Hanover ruled
Britain from 1714 until Victoria’s death; Hanover and Oldenburg branches remain linked to European royal families. Calenberg became Hanover’s core, while
Hanover’s Ernest Augustus inherited its throne in 1837 under Salic law. Other topics include Silesian Bernstadt, Tus
</item 15>

<item 16>
House of Saxe-Coburg and Gotha
The House of Saxe-Coburg and Gotha ( ; German: "") is a German dynasty that ruled the duchy of Saxe-Coburg and Gotha, which was one of the Ernestine duchies.

 It is a cadet branch of the Saxon House of Wettin.
</item 16>

<item 17>
Duke of Bedford
Duke of Bedford (named after Bedford, England) is a title that has been created six times (for five distinct people) in the Peerage of England.

 The first and second creations came in 1414 in favour of Henry IV's third son, John, who later served as regent of France.

 He was made Earl of Kendal at the same time and was made Earl of Richmond later the same year.

 The titles became extinct on his death in 1435.

 The third creation came in 1470 in favour of George Neville, nephew of Warwick the Kingmaker.

 He was deprived of the title by Act of Parliament in 1478.

 The fourth creation came 1478 in favour of George, the third son of Edward IV.

 He died the following year at the age of two.

 The fifth creation came in 1485 in favour of Jasper Tudor, half-brother of Henry VI and uncle of Henry VII.

 He had already been created Earl of Pembroke in 1452.

 However, as he was a Lancastrian, his title was forfeited between 1461 and 1485 during the predominance of the House of York.
</item 17>

<item 18>
Governance of England
There has not been a government of England since 1707 when the Kingdom of England ceased to exist as a sovereign state, as it merged with the Kingdom of
Scotland to form the Kingdom of Great Britain.

 Kingdom of Great Britain continued from 1707 until 1801 when it merged with the Kingdom of Ireland to form the United Kingdom of Great Britain and Ireland,
which itself became the United Kingdom of Great Britain and Northern Ireland (UK) in 1922 (in reality; in name in 1927) upon independence for most of the island
of Ireland.

 The UK since then has gone through significant change to its system of government, with devolved parliaments, assemblies and governments in Scotland, Wales and
Northern Ireland.

 England, however, remains under the full jurisdiction, on all matters, of the Parliament of the United Kingdom of Great Britain and Northern Ireland and the UK
government as no devolved administration has been created for England within the new structure.

 This situation has led to the anomaly, known as the West Lothian question, which is that Scottish Members of Parliament (MPs) are able to vote on legislation
that affects only England whereas English MPs can not vote on certain Scottish matters due to devolution.
</item 18>

<item 19>
Westminster system
The Westminster system is a parliamentary system of government modelled after that which developed in the United Kingdom.

 This term comes from the Palace of Westminster, the seat of the British parliament.
</item 19>

<item 20>
Ernest Augustus, King of Hanover
Ernest Augustus (5 June 1771 – 18 November 1851) was King of Hanover from 20 June 1837 until his death.

 He was the fifth son and eighth child of King George III of the United Kingdom and Hanover.

 As a fifth son, Ernest seemed unlikely to become a monarch, but none of his four elder brothers had a legitimate son who survived infancy.

 The Salic Law, which barred succession to or through a female, prevailed in Hanover; therefore, when his elder brother King William IV died in 1837, Ernest
succeeded him as King of Hanover.

 In the United Kingdom the succession to the monarchy was determined by primogeniture and his niece Victoria succeeded to the throne, thus ending the personal
union between the British Isles and Hanover that had existed since 1714.
</item 20>
=== END ITEM id=8a7ca7497e37f967 ===

=== ITEM id=3afb67366bb7bc7e ===
Gold sentences and facts:
Sentence 0: Top 20 rankings as of 16 October 2017 Rank Change Team Points Germany 1631 Brazil 1619 Portugal 1446 Argentina 1445 5 Belgium 1333 6 Poland 1323 7 France 1226 8 Spain 1218 9 Chile 1173 10 Peru 1160 11 Switzerland 1134 12 England 1116 13 Colombia 1095 14 Wales 1072 15 Italy 1066 16 Mexico 1060 17 Uruguay 1034 18 Croatia 1013 19 7 Denmark 1001 20 9 Netherlands 931 * Change from 14 September 2017 Complete rankings at FIFA.com
  Fact 0.0: The top 20 rankings are as of 16 October 2017.
  Fact 0.1: Germany is ranked 1 with 1631 points.
  Fact 0.2: Brazil is ranked 2 with 1619 points.
  Fact 0.3: Portugal is ranked 3 with 1446 points.
  Fact 0.4: Argentina is ranked 4 with 1445 points.
  Fact 0.5: Belgium is ranked 5 with 1333 points.
  Fact 0.6: Poland is ranked 6 with 1323 points.
  Fact 0.7: France is ranked 7 with 1226 points.
  Fact 0.8: Spain is ranked 8 with 1218 points.
  Fact 0.9: Chile is ranked 9 with 1173 points.
  Fact 0.10: Peru is ranked 10 with 1160 points.
  Fact 0.11: Switzerland is ranked 11 with 1134 points.
  Fact 0.12: England is ranked 12 with 1116 points.
  Fact 0.13: Colombia is ranked 13 with 1095 points.
  Fact 0.14: Wales is ranked 14 with 1072 points.
  Fact 0.15: Italy is ranked 15 with 1066 points.
  Fact 0.16: Mexico is ranked 16 with 1060 points.
  Fact 0.17: Uruguay is ranked 17 with 1034 points.
  Fact 0.18: Croatia is ranked 18 with 1013 points.
  Fact 0.19: Denmark is ranked 19 with 1001 points and has a rank change of 7.
  Fact 0.20: Netherlands is ranked 20 with 931 points and has a rank change of 9.
  Fact 0.21: The rank changes are measured from 14 September 2017.
  Fact 0.22: The complete rankings are available at FIFA.com.

Retrieved items:
<item 1>
FIFA World Rankings
2004 , 2005 & 2006 ) 3 ( 2007 , 2009 & 2016 ) 2 ( 1993 & 2001 ) Spain 6 ( 2008 , 2009 , 2010 , 2011 , 2012 & 2013 ) 1 ( 1994 ) 3 ( 2002 , 2003 & 2015 ) Germany
2 ( 1993 & 2014 ) 6 ( 1995 , 1996 , 1997 , 2008 , 2012 & 2013 ) 4 ( 1998 , 2010 , 2011 & 2016 ) Argentina 2 ( 2007 & 2016 ) 3 ( 2001 , 2014 & 2015 ) 5 ( 2000 ,
2004 , 2006 , 2012 & 2013 ) France 1 ( 2001 ) 5 ( 1998 , 2000 , 2002 ,
</item 1>

<item 2>
FIFA World Rankings
Travour.com. 1 June 2006 . Archived from the original on 14 June 2006 . Jump up ^ Cummings , Michael . `` FIFA World Rankings Place Brazil 18th , Reinforce
Flawed Nature of System '' . Retrieved 21 May 2013 . Jump up ^ Freitas , Paulo . `` Scolari blames FIFA for Brazil 's poor ranking '' . Retrieved 16 June 2013 .
^ Jump up to : Burnton , Simon ( 17 October 2013 ) . `` With a bit of planning England could have been seeded ahead of the Swiss '' . The Guardian . Retrieved
15 June 2015 . Jump up ^ `` Romania , Wales set to be surprise World Cup top seeds '' . USA Today . Associated Press . 23 July 2015 . Retrieved 29 July 2015 .
Romania took advice from a consultant who decoded some mysteries of a ranking system used by FIFA since 1992 . Jump up ^ Gavril , Victor ( 5 July 2015 ) .
</item 2>

<item 3>
FIFA World Rankings
The teams of the member nations of FIFA , football 's world governing body , are ranked based on their game results with the most successful teams being ranked
highest . The rankings were introduced in December 1992 , and eight teams ( Argentina , Belgium , Brazil , France , Germany , Italy , the Netherlands and Spain
) have held the top position , of which Brazil have spent longest ranked first . A points system is used , with points being awarded based on the results of all
FIFA - recognised full international matches . Under the existing system , rankings are based on a team 's performance over the last four years , with more
recent results and more significant matches being more heavily weighted to help reflect the current competitive state of a team . The ranking system was most
recently revamped after the 2006 World Cup , with the first edition of the new series of rankings issued on 12 July 2006 . The most significant change is that
the rankings are now based on results over the previous four years instead of the previous eight years .
</item 3>

<item 4>
FIFA World Rankings
FIFA. 24 August 2011 . Archived from the original on 25 September 2011 . Retrieved 26 August 2011 . Jump up ^ Team of the Year Award 2010 Archived 18 December
2010 at the Wayback Machine . on the FIFA website Jump up ^ Best Mover of the Year Archived 20 July 2008 at the Wayback Machine . on the FIFA website Jump up ^
Spain on top and Wales highest climber on the FIFA website Jump up ^ Top Team and the Best Mover of the Year on the FIFA website ( PDF ) Jump up ^ Spain finish
2012 on top , Colombia in fifth . FIFA.com . Retrieved on 12 August 2013 . Jump up ^ `` Spain on top , Ukraine highest climber '' . fifa.com. 19 December 2013 .
Retrieved 19 December 2013 . Jump up ^ `` Germany conquer 2014 , Belgium , Slovakia impress '' . fifa.com. 18 December 2014 . Retrieved 18 December 2014 . Jump
up ^ `` Belgium and Turkey claim awards , Hungary return '' .
</item 4>

<item 5>
FIFA World Rankings
Contents ( hide ) 1 History 1.1 1993 -- 1998 calculation method 1.2 1999 ranking system update 1.3 1999 -- 2006 calculation method 1.4 2006 ranking system
update 2 Rank leaders 3 Uses of the rankings 4 Criticism 5 Current calculation method 5.1 International `` A '' matches 5.2 Win , draw or defeat 5.3 Match
status 5.4 Opponent strength 5.5 Regional strength 5.6 Assessment period 5.7 Ranking formula 5.8 Examples 6 Awards 6.1 Team of the Year 6.1. 1 Performances by
countries 6.2 Best Mover of the Year 7 Ranking schedule 8 See also 9 Notes and references 10 External links History ( edit ) In December 1992 , FIFA first
published a listing in rank order of its member associations to provide a basis for comparison of the relative strengths of these teams . From the following
August , this list was more frequently updated , to be published most months .
</item 5>

<item 6>
FIFA World Rankings
The perceived flaws in the FIFA system have led to the creation of a number of alternative rankings from football statisticians , including the World Football
Elo Ratings and the rec. sport. soccer Statistics Foundation rankings . The current system has been criticised for being open to abuse . National teams can
maintain a higher average score by playing fewer friendly matches , particularly against weaker opponents . For example , Switzerland were seeded for the 2014
World Cup draw , largely thanks to only playing three friendly matches in the previous year . Switzerland would have reduced their rating if they had played any
more friendlies , as their average score was greater than the maximum possible score from winning a friendly match against the top - ranked nation . Romania
were one of the surprise seeds for the 2018 World Cup preliminary draw after taking advice from a consultant and playing only one friendly in the year before
the draw . Lastly , the use of regional strength multiplier in the ranking determination formula has been accused of further reinforcing and perpetuating the
bias for and against certain regions . FIFA 's use of regional multiplier has been cited as a primary reason why most teams in AFC and CONCACAF have
significantly lower FIFA rankings compared to their Elo rating based rankings .
</item 6>

<item 7>
FIFA World Rankings
Jump up ^ `` Belgium and Turkey claim awards , Hungary return '' . fifa.com. 3 December 2015 . Archived from the original on 21 July 2016 . Retrieved 15
December 2015 . Jump up ^ `` Argentina and France take Ranking awards '' . fifa.com. 22 December 2016 . Archived from the original on 22 December 2016 .
Retrieved 12 December 2016 . Jump up ^ Men 's Ranking Procedure on the FIFA website External links ( edit ) FIFA World Ranking FIFA rankings : A Guide to the
very first ' 93 revision ( RSSSF ) How the FIFA men 's rankings are calculated Interactive world map of the FIFA rankings FIFA History of FIFA FIFA Anthem FIFA
Congress FIFA Council FIFA Ethics Committee FIFA headquarters Football at the Summer Olympics List of football federations International Football Association
Board Timeline of association football Football codes Association football Beach soccer Futsal Confederations AFC CAF CONCACAF CONMEBOL OFC UEFA Men 's
tournaments FIFA World Cup FIFA Confederations Cup FIFA U-20 World Cup FIFA U-17 World Cup FIFA Club World Cup FIFA Futsal World Cup FIFA Beach Soccer World Cup
Blue Stars /
</item 7>

<item 8>
FIFA World Rankings
FIFA World rankings - wikipedia FIFA World rankings This is the latest accepted revision , reviewed on 25 October 2017 . Jump to : navigation , search This
article is about the men 's rankings . For the women 's rankings , see FIFA Women 's World Rankings . Top 20 rankings as of 16 October 2017 Rank Change Team
Points Germany 1631 Brazil 1619 Portugal 1446 Argentina 1445 5 Belgium 1333 6 Poland 1323 7 France 1226 8 Spain 1218 9 Chile 1173 10 Peru 1160 11 Switzerland
1134 12 England 1116 13 Colombia 1095 14 Wales 1072 15 Italy 1066 16 Mexico 1060 17 Uruguay 1034 18 Croatia 1013 19 7 Denmark 1001 20 9 Netherlands 931 * Change
from 14 September 2017 Complete rankings at FIFA.com The FIFA World Ranking is a ranking system for men 's national teams in association football , currently
led by Germany .
</item 8>

<item 9>
FIFA World Rankings
Jump up ^ `` Soccer : Quirky FIFA rankings system sees Israel climb to # 15 '' . The Jerusalem Post . 13 November 2008 . Archived from the original on 16
November 2008 . Retrieved 13 February 2009 . Israel continued its baffling rise up the FIFA rankings on Wednesday , climbing one more position to a best - ever
15th in the world . Amazingly , the national team , which has n't reached a major tournament since the 1970 World Cup , is ahead of such teams as Greece ( 18 )
, Nigeria ( 22 ) , Sweden ( 29 ) , Scotland ( 33 ) , Denmark ( 34 ) and the Republic of Ireland ( 36 ) Jump up ^ `` The Last Word : It 's time to get rid of the
FIFA rankings '' . The Jerusalem Post . 14 November 2008 . Archived from the original on 16 November 2008 . Retrieved 13 February 2009 .
</item 9>

<item 10>
FIFA World Rankings
Retrieved 28 March 2008 . Jump up ^ `` Women 's World Ranking Procedure '' . FIFA . Retrieved 28 March 2008 . Jump up ^ `` Great expectations '' . FIFA. 17 May
2006 . Archived from the original on 12 June 2008 . Retrieved 28 March 2008 . Jump up ^ `` FIFA Ranking : Netherlands dethrone Spain '' .
Football-Rankings.info. 12 August 2011 . Retrieved 24 August 2011 . Jump up ^ `` Brazil back on top of FIFA Ranking , Netherlands slump to record low '' . ESPN
. 29 March 2017 . Retrieved 29 March 2017 . Jump up ^ `` Fifa rankings : Northern Ireland reach highest point as Germany lead the way '' . BBC news . 6 July
2017 . Retrieved 8 July 2017 . Jump up ^ `` FIFA Organising Committee approves Final Draw procedure '' . FIFA. 2 December 2009 . Archived from the original on
25 December 2011 .
</item 10>

<item 11>
FIFA World Rankings
However , criticism regarding the unrealistic ranking continued even after the introduction of the new formula . Israel 's climb to 15th in November 2008 raised
a few eyebrows even in the Israeli press , with the team missing a huge opportunity to break into the top 10 after conceding a last gasp equaliser against
Latvia . Similarly , Belgium 's rank of world number 1 in November 2015 was met with skepticism in the press , given that Belgium had only played in one
tournament final stage in the past 13 years . Prior to July 2006 , one of the main criticisms was that the rankings considered the performances of teams over an
eight - year period , and that teams ' ranking positions did not correlate to their recent performances . This criticism has lessened somewhat with the
introduction of a new formula , reflecting results over a four - year period , introduced in July 2006 . However , problems remain , particularly that hosts of
some major tournaments do not take part in qualifying rounds , and instead participate only in friendlies which offer fewer points . This has been a factor
which has resulted in 2014 World Cup hosts Brazil falling to a record low ranking of 22nd in the world .
</item 11>

<item 12>
FIFA World Rankings
In July 2014 , Germany took over the lead once again , having won the 2014 FIFA World Cup . In July 2015 , Argentina reached the top spot for the first time
since 2008 , after reaching both the 2014 FIFA World Cup Final , as well as the 2015 Copa America Final . In November 2015 , Belgium became the leader in the
FIFA rankings for the first time , after topping their Euro 2016 qualifying group . Belgium led the rankings until April 2016 , when Argentina returned to the
top . On April 6 , 2017 , Brazil returned to the No. 1 spot for the first time since just prior to the 2010 World Cup , but Germany regained the top spot in
July after winning the Confederations Cup . Uses of the rankings ( edit ) The rankings are used by FIFA to rank the progression and current ability of the
national football teams of its member nations , and claims that they create `` a reliable measure for comparing national A-teams '' . They are used as part of
the calculation , or the entire grounds to seed competitions .
</item 12>

<item 13>
FIFA World Rankings
Archived from the original on 25 December 2011 . Retrieved 13 April 2011 . Jump up ^ `` Olympics -- updated draw procedure , with teams '' . CAFOnline.com .
Confederation of African Football . 12 April 2011 . Retrieved 13 April 2011 . ^ Jump up to : `` The world rankings riddle '' . BBC Sport. 21 December 2000 .
Jump up ^ `` FIFA adapting new world rankings '' ( PDF ) . Associated Press . 2 June 2006 . Retrieved 23 July 2017 . Jump up ^ `` FIFA chief praises IFA 's work
'' . The Jerusalem Post . 29 August 2008 . Archived from the original on 27 April 2011 . Retrieved 13 February 2009 . Blatter was also asked about Israel 's
unrealistic FIFA ranking . Despite failing to qualify for a major tournament in 38 years , the national team is currently ranked number 16 in the world , ahead
of such team as Greece , Sweden and Denmark , and just two places below England .
</item 13>

<item 14>
FIFA World Rankings
From the following August , this list was more frequently updated , to be published most months . Significant changes were implemented in January 1999 and again
in July 2006 , as a reaction to criticisms of the system . Historical records of the rankings , such as listed at FIFA.com , reflect the method of calculation
in use at the time , as the current method has not been applied retrospectively to rankings prior to July 2006 . Membership of FIFA has expanded from 167 to 209
since the rankings began ; all 209 members are currently included in the rankings . 1993 -- 1998 calculation method ( edit ) The ranking formula used from
August 1993 until December 1998 was very simplistic and quickly became noticed for its lack of supporting factors . When the rankings were initially introduced
, a team received one point for a draw or three for a victory in FIFA - recognised matches -- much the same as a traditional league scoring system . This was a
quite simplistic approach , however , and FIFA quickly realised that there were many factors affecting international matches .
</item 14>

<item 15>
FIFA World Rankings
The table below shows the three best teams of each year . Year First place Second place Third place 1993 Germany Italy Brazil 1994 Brazil Spain Sweden 1995
Brazil Germany Italy Brazil Germany France 1997 Brazil Germany Czech Republic 1998 Brazil France Germany 1999 Brazil Czech Republic France 2000 Brazil France
Argentina 2001 France Argentina Brazil 2002 Brazil France Spain 2003 Brazil France Spain Brazil France Argentina 2005 Brazil Czech Republic Netherlands 2006
Brazil Italy Argentina 2007 Argentina Brazil Italy 2008 Spain Germany Netherlands 2009 Spain Brazil Netherlands Spain Netherlands Germany 2011 Spain Netherlands
Germany 2012 Spain Germany Argentina 2013 Spain Germany Argentina 2014 Germany Argentina Colombia 2015 Belgium Argentina Spain 2016 Argentina Brazil Germany
Performances by countries ( edit ) Team First place Second place Third place Brazil 12 ( 1994 , 1995 , 1996 , 1997 , 1998 , 1999 , 2000 , 2002 , 2003 , 2004 ,
2005 & 2006 ) 3 ( 2007 ,
</item 15>

<item 16>
FIFA World Rankings
FIFA Puskás Award FIFA Women 's World Cup awards FIFA World Coach of the Year FIFA World Cup All - Time Team FIFA World Cup Dream Team FIFA World Cup awards
FIFA World Player of the Year The Best FIFA Football Awards Rankings FIFA World Rankings FIFA World Ranking system ( 1999 -- 2006 ) FIFA Women 's World Rankings
Congresses 51st ( Paris 1998 ) 53rd ( Seoul 2002 ) 61st ( Zürich 2011 ) 65th ( Zürich 2015 ) Extraordinary ( Zürich 2016 ) Corruption `` FIFA 's Dirty Secrets
'' Garcia Report 2015 FIFA corruption case List of banned football officials Others FIFA ( video game series ) List of FIFA country codes FIFA Disciplinary Code
FIFA Fan Fest FIFA Futbol Mundial FIFA eligibility rules FIFA International Match Calendar FIFA International Referees List FIFA Master FIFA Transfer Matching
System FIFA World Cup Trophy Non-FIFA United Passions International association football FIFA Federations Teams Competitions World Cup U-17 U-20 Confederations
Cup Olympics Youth Olympics Universiade World Rankings The Best FIFA Football Awards Timeline of association football Comparison of association football and
futsal Africa CAF -- Africa Cup of Nations U-23
</item 16>

<item 17>
FIFA World Rankings
Current calculation method ( edit ) After the 2006 FIFA World Cup , a revised calculation procedure for the FIFA rankings was introduced , with a significantly
simplified procedure . The new rankings were compiled in response to criticism from the media . Meetings were attended by FIFA staff and external experts and a
large amount of research was conducted by this group , resulting in the new ranking system . The new system was confirmed in Leipzig on 7 December 2005 by a
committee of FIFA executives . Notable changes include the dropping of the home or away advantage and number of goals from the calculation , and the
simplification of many aspects of the system . The system , like the previous ones , is extremely similar to that of a league , though with changes made to
ensure that it is still representative of the teams ' performance despite playing differing numbers of matches per annum , and the differing strength of
opposition that teams have to face . The factors taken into account are as follows : Match result Match status Opposition strength Regional strength Teams '
actual scores are a result of the average points gained over each calendar year ; matches from the previous four years are considered , with more weight being
given to recent ones .
</item 17>

<item 18>
FIFA World Rankings
Rank leaders ( edit ) FIFA World Ranking Leaders When the system was introduced , Germany débuted as the top - ranked team following their extended period of
dominance in which they had reached the three previous FIFA World Cup finals , winning one of them . Brazil took the lead in the run up to the 1994 FIFA World
Cup after winning eight and losing only one of nine qualification matches , while on the way scoring twenty goals and conceding just four . Italy then led for a
short time on the back of their own equally successful World Cup qualifying campaign , after which the top place was re-claimed by Germany . Brazil 's success
in their lengthy qualifying campaign returned them to the lead for a brief period . Germany led again during the 1994 World Cup , until Brazil 's victory in
that competition gave them a large lead that would stand up for nearly seven years , until they were surpassed by a strong France team that captured both the
1998 FIFA World Cup and the 2000 European Football Championship .
</item 18>

<item 19>
FIFA World Rankings
The change is perceived to respond to criticisms that the FIFA World Rankings , based upon the previous calculation method in use from January 1999 to June 2006
, did not effectively reflect the relative strengths of the national teams . Alternative systems have been devised , such as the World Football Elo Ratings ,
based on the Elo rating system used in chess and Go , ranking teams . In September 2017 , FIFA announced they were reviewing the ranking system and will decide
after the end of the 2018 FIFA World Cup qualification if any changes are to be made to improve the ranking .
</item 19>

<item 20>
FIFA World Rankings
Retrieved 13 February 2009 . So the news this week that Israel has risen another place to number 15 in the latest FIFA rankings , above Mexico ( 25 ) , Nigeria
( 22 ) , the US ( 24 ) and Colombia ( 40 ) , only serves to underline the futility of the ranking system . Jump up ^ `` FIFA Ranking : November 2008 preview (
II ) '' . Football-Rankings.info. 20 October 2008 . Retrieved 13 February 2009 . Israel will improve ( again ! ) their best ever ranking , climbing one place to
15th . With a win ( instead of a draw ) against Latvia they would have been tied for 8th place with Russia . Jump up ^ Alistair Tweedale ( 13 October 2015 ) .
`` Belgium rise to No1 in Fifa world rankings after they beat Israel -- despite playing one tournament in 13 years '' . The Telegraph . Retrieved 14 November
2015 . Jump up ^ `` FIFA Rankings '' . Travour.com. 1 June 2006 .
</item 20>
=== END ITEM id=3afb67366bb7bc7e ===
