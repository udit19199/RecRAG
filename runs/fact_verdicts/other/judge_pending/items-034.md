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

=== ITEM id=b3478374a2af4af6 ===
Gold sentences and facts:
Sentence 0: The Quebec Winter Carnival or the Carnaval de Québec is a pre-Lenten festival held in Quebec City . After being held intermittently since 1894 , the Carnaval de Québec has been celebrated annually since 1955 . That year Bonhomme Carnaval , the mascot of the festival , made his first appearance . Up to one million people attended the Carnaval de Québec in 2006 making it the largest winter festival in the world .
  Fact 0.0: The Quebec Winter Carnival (Carnaval de Québec) is a pre-Lenten festival.
  Fact 0.1: The Carnaval de Québec is held in Quebec City.
  Fact 0.2: The Carnaval de Québec was held intermittently after 1894.
  Fact 0.3: The Carnaval de Québec has been celebrated annually since 1955.
  Fact 0.4: In 1955, Bonhomme Carnaval, the mascot of the festival, made his first appearance.
  Fact 0.5: Up to one million people attended the Carnaval de Québec in 2006.
  Fact 0.6: In 2006, the Carnaval de Québec was the largest winter festival in the world.

Retrieved items:
<item 1>
Quebec Winter Carnival
Free outdoor public banquets ( brunch , breakfast , etc . ) . . The Canadian , Québécois , International and Student artist snow sculpture contests on the
Plains of Abraham , the main setting of the carnival . The Plains are a public city park and stay open for leisure activities , including snowshoeing and
cross-country skiing trails , during carnival time . Part of the Plains around the Citadel is transformed into an outdoor winter amusement park with various
family - themed activities , including the display of the three main snow - sculpting contests ( Canada 's provinces , Quebec 's regions , International ) and
the traditional bikini snow bath event ( bain de neige ) Outdoor dance parties are held at the Ice Palaces . Kiosks and other outlets in the city sell the
Bonhomme effigy tag that grants admission into most of the events , although some are free outside the main site . Most commercial main streets are decorated
and some bars and restaurants set up a winter patio in front of their establishments . Bonhomme -- short for bonhomme de neige ( `` snowman '' ) is the official
ambassador of the festivities , the castle lord of the Ice Palace .
</item 1>

<item 2>
God Save the Queen
Prime Minister Lester B. Pearson in 1964 said one song would have to be chosen as the country 's national anthem and , three years later , he advised Governor
General Georges Vanier to appoint the Special Joint Committee of the Senate and House of Commons on the National and Royal Anthems . Within two months , on 12
April 1967 , the committee presented its conclusion that `` God Save the Queen '' , whose music and lyrics were found to be in the public domain , should be
designated as the Royal Anthem of Canada and `` O Canada '' as the national anthem , one verse from each , in both official languages , to be adopted by
parliament . The group was then charged with establishing official lyrics for each song ; for `` God Save the Queen '' , the English words were those inherited
from the United Kingdom and the French words were taken from those that had been adopted in 1952 for the coronation of Elizabeth II . When the bill pronouncing
`` O Canada '' as the national anthem was put through parliament , the joint committee 's earlier recommendations regarding `` God Save the Queen '' were not
included .
</item 2>

<item 3>
Quebec Winter Carnival
Bonhomme is described as a seven - foot - tall , four - hundred pound snowman sporting a red cap , black buttons and a ceinture fléchée . It is traditional to
drink Caribou , a hot alcoholic beverage , to keep warm . The public auction is a fundraising event in aid of the carnival . This auction features many goods
and services donated for silent auction and live auction . Feasts and restaurants ( edit ) The Business Leaders ' Luncheon , organized by the Québec City
Chamber of Commerce . The Calgary Stampede Flap Jack Breakfast . In 2008 , carnival - goers were served by Prime Minister Stephen Harper . The ' Restaurant
Partners ' Campaign is a 179 - day promotion during which Québec City restaurants offer customers a special menu for a fixed price throughout the carnival (
including appetizer , soup , or salad , a main course , and a dessert ) . Races and tournaments ( edit ) A sleigh race in which drivers and their horses take
part in a single - and double - harness race on the Plains of Abraham . An Ice canoe race on the St. Lawrence river .
</item 3>

<item 4>
Quebec Winter Carnival
Frommer 's Canada : With the best hiking & outdoor adventures . John Wiley & Sons . p. 300 . ISBN 978 - 0 - 470 - 04457 - 5 . Jump up ^
https://www.theglobeandmail.com/life/travel/activities-and-interests/the-snowman-behind-the-legend-get-to-know-quebecs-beloved-bonhomme/article37716316/ Quebec
Winter Carnaval virtual tour in panoramic photography Tornoipee-wee.qc.ca Fissnowboard.com Icehotel-canada.com Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Quebec_Winter_Carnival&oldid=822352977 '' Categories : Tourist attractions in Quebec City Festivals in Quebec City
Winter festivals in Canada Mardi Gras 1894 establishments in Quebec Hidden categories : Articles needing additional references from January 2018 All articles
needing additional references Quebec articles missing geocoordinate data All articles needing coordinates Talk Contents About Wikipedia Deutsch Español Français
한국어 日本 語 Português Svenska Edit links This page was last edited on 25 January 2018 , at 21 : 54 .
</item 4>

<item 5>
Quebec Winter Carnival
An Ice canoe race on the St. Lawrence river . The Québec International Pee - Wee Hockey Tournament ( not officially part of the carnival program since 1977 ) .
The Snowboard World Cup in Quebec City ( not part of the carnival official program ) . Also not part of the official program but worth a visit or a stay , the
Quebec City Ice Hotel is open every year from early January to late March with its bar , nightclub , exhibition galleries and ceremonial chapel . Gallery ( edit
) Ice sculpture ( 2005 ) Family venue ( 2006 ) Ice Palace ( 2009 ) Parade in Montreal ( 2011 ) Canoe race ( 2011 ) Ice Palace ( 2011 ) Toboggan at Terrasse
Dufferin References ( edit ) Jump up ^ Daniel Shafto ( 1 January 2009 ) . Carnival . Infobase Publishing . p. 80 . ISBN 978 - 1 - 4381 - 2660 - 9 . Jump up ^
Hilary Davidson ; Paul Karr ; Herbert Bailey Livesey ; Bill McRae ; Donald Olson ( 14 August 2006 ) .
</item 5>

<item 6>
2018 Winter Olympics
Jump up ^ `` Pyeongchang 2018 Winter Olympics '' . worldcurling.org . Retrieved 23 July 2016 . Jump up ^ `` ISU Communication no . 2136 '' . International
Skating Union . Retrieved 31 December 2017 . Jump up ^ `` PyeongChang 2018 Launches Official Emblem '' . olympic.org . International Olympic Committee .
Retrieved 12 August 2016 . Jump up ^ `` PyeongChang 2018 Pictograms '' . The PyeongChang 2018 Olympic and Paralympic Winter Games . 25 January 2017 . Retrieved
30 May 2017 . Jump up ^ `` Tiger and bear mascots unveiled for Pyeongchang 2018 Winter Olympics and Paralympics '' . insidethegames.biz . Dunsar Media Company
Limited . 2 June 2016 . Retrieved 16 November 2017 .
</item 6>

<item 7>
Loyalist (American Revolution)
Of the 46,000 who went to Canada , 10,000 went to Quebec , especially what is now modern - day Ontario , the rest to Nova Scotia and PEI . Realizing the
importance of some type of consideration , on November 9 , 1789 , Lord Dorchester , the governor of Quebec , declared that it was his wish to `` put the mark of
Honour upon the Families who had adhered to the Unity of the Empire . '' As a result of Dorchester 's statement , the printed militia rolls carried the notation
: Those Loyalists who have adhered to the Unity of the Empire , and joined the Royal Standard before the Treaty of Separation in the year 1783 , and all their
Children and their Descendants by either sex , are to be distinguished by the following Capitals , affixed to their names : U.E. Alluding to their great
principle The Unity of the Empire . The postnominals `` U.E. '' are rarely seen today , but the influence of the Loyalists on the evolution of Canada remains .
</item 7>

<item 8>
God Save the Queen
It is sometimes played or sung together with the national anthem , `` O Canada '' , at private and public events organised by groups such as the Government of
Canada , the Royal Canadian Legion , police services , and loyal groups . The governor general and provincial lieutenant governors are accorded the `` Viceregal
Salute '' , comprising the first three lines of `` God Save the Queen '' , followed by the first and last lines of `` O Canada '' . `` God Save the Queen '' has
been sung in Canada since the late 1700s and by the mid 20th century was , along with `` O Canada '' , one of the country 's two de facto national anthems , the
first and last verses of the standard British version being used . By - laws and practices governing the use of either song during public events in
municipalities varied ; in Toronto , `` God Save the Queen '' was employed , while in Montreal it was `` O Canada '' .
</item 8>

<item 9>
God Save the Queen
Jump up ^ MacLeod 2008 , pp. 54 , I ^ Jump up to : Kallmann , Helmut , `` The Canadian Encyclopedia '' , in Marsh , James Harley , Encyclopedia of Music in
Canada > Musical Genres > National and royal anthems , Toronto : Historica Foundation of Canada , archived from the original on 10 October 2011 , retrieved 25
June 2010 Jump up ^ Office of the Lieutenant Governor of Nova Scotia . `` History of the Lieutenant Governor > Royal Salute > Royal Salute ( Formerly known as
the Vice-Regal Salute ) '' . Queen 's Printer for Nova Scotia . Archived from the original on 30 April 2010 . Retrieved 25 June 2010 . Jump up ^ Hoiberg , Dale
( ed . ) , `` Encyclopædia Britannica '' , O Canada , Toronto : Encyclopædia Britannica , Inc. , retrieved 25 June 2010 Jump up ^ Citizenship and Immigration
Canada ( 2009 ) . Discover Canada ( PDF ) . Ottawa : Queen 's Printer for Canada . p. 2 .
</item 9>

<item 10>
Graph query row:
entity: Bonhomme Carnaval
relationship: RELATED_TO
role: mascot
carnival: Quebec Winter Carnival
</item 10>

<item 11>
God Save the Queen
The Department of National Defence and the Canadian Forces regulates that `` God Save the Queen '' be played as a salute to the monarch and other members of the
Canadian Royal Family , though it may also be used as a hymn , or prayer . The words are not to be sung when the song is played as a military royal salute and
is abbreviated to the first three lines while arms are being presented . Elizabeth II stipulated that the arrangement in G major by Lieutenant Colonel Basil H.
Brown be used in Canada . The authorised version to be played by pipe bands is Mallorca . Lyrics in Canada ( edit ) The first verse of `` God Save the Queen ''
has been translated into French , as shown below : Dieu protège la reine Notre gracieuse reine ! Vive la reine ! Qu'un règne glorieux Long et victorieux , Rende
son peuple heureux . Vive la reine !
</item 11>

<item 12>
God Save the Queen
Queen 's Printer for Canada . Retrieved 5 July 2010 . Jump up ^ Remembrance Day ( PDF ) , Vancouver Board of Parks and Recreation , 11 November 2009 , archived
from the original ( PDF ) on 7 July 2011 , retrieved 5 July 2010 Jump up ^ `` Honours and Salutes '' . Queen 's Printer for Canada . Retrieved 4 March 2017 . ^
Jump up to : Bélanger , Claude . `` The Quebec History Encyclopedia '' . In Marianopolis College . National Anthem of Canada . Montreal : Marianopolis College .
Retrieved 5 July 2010 . ^ Jump up to : Department of Canadian Heritage . `` National Anthem : O Canada > Parliamentary Action '' . Queen 's Printer for Canada .
Retrieved 29 June 2010 . ^ Jump up to : Department of National Defence ( 1 April 1999 ) , The Honours , Flags and Heritage Structure of the Canadian Forces (
PDF ) , Ottawa : Queen 's Printer for Canada , p.
</item 12>

<item 13>
God Save the Queen
In some countries it remains as one of the official national anthems , such as in New Zealand , or as an official royal anthem , as is the case in Australia ,
Canada , Jamaica , and Tuvalu , to be played during formal ceremonies involving national royalty or vice-royalty . Australia ( edit ) Further information :
Australian royal symbols § Verbal and musical symbols In Australia , the song has standing through a Royal Proclamation issued by Governor - General Sir Ninian
Stephen on 19 April 1984 . It declared `` God Save the Queen '' to be the Royal Anthem and that it is to be played when the Australian monarch or a member of
the Royal Family is present , though not exclusively in such circumstances . The same proclamation made `` Advance Australia Fair '' the national anthem and the
basis for the `` Vice-Regal Salute '' ( the first four and last two bars of the anthem ) . Prior to 1984 , `` God Save the Queen '' was the national anthem of
Australia . Canada ( edit ) Further information : Canadian royal symbols § Verbal and musical symbols , and Anthems and nationalistic songs of Canada By
convention , `` God Save the Queen '' is the Royal Anthem of Canada .
</item 13>

<item 14>
God Save the Queen
Ottawa : Queen 's Printer for Canada . p. 2 . ISBN 978 - 1 - 100 - 12739 - 2 . Retrieved 16 January 2011 . Jump up ^ Alberta Police and Peace Officers '
Memorial Day 2009 Order of Service , Queen 's Printer for Alberta , 27 September 2009 access - date = requires url = ( help ) Jump up ^ Department of Canadian
Heritage . `` Ceremonial and Canadian Symbols Promotion > The National Flag of Canada '' . Queen 's Printer for Canada . Retrieved 5 July 2010 . Jump up ^ Royal
Canadian Legion Dominion Command ( 4 November 2009 ) . `` National Remembrance Day Ceremony '' . Royal Canadian Legion . Archived from the original on 12 March
2010 . Retrieved 5 July 2010 . Jump up ^ Department of Veterans Affairs . `` Canada Remembers > Partnering Opportunities > Community Engagement Partnership Fund
> Nova Scotia > Community Engagement Partnership Fund : Nova Scotia '' . Queen 's Printer for Canada . Retrieved 5 July 2010 .
</item 14>

<item 15>
Quebec Winter Carnival
Quebec winter carnival - wikipedia Quebec winter carnival Jump to : navigation , search This article needs additional citations for verification . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2018 ) ( Learn how and when to
remove this template message ) Quebec Winter Carnival Carnaval de Québec Bonhomme Carnaval in 2011 Genre Festival Begins End of January Ends Mid February
Frequency Annually Location ( s ) Quebec City Country Canada Website Carnaval de Québec The Quebec Winter Carnival or the Carnaval de Québec is a pre-Lenten
festival held in Quebec City . After being held intermittently since 1894 , the Carnaval de Québec has been celebrated annually since 1955 . That year Bonhomme
Carnaval , the mascot of the festival , made his first appearance . Up to one million people attended the Carnaval de Québec in 2006 making it the largest
winter festival in the world .
</item 15>

<item 16>
Loyalist (American Revolution)
It was returned to her heirs in 1783 , after she and her husband had died . Loyalism in Canada ( edit ) `` Tory Refugees on their way to Canada '' by Howard
Pyle Rebel agents were active in Quebec ( which was then frequently called `` Canada '' , the name of the earlier French province ) in the months leading to the
outbreak of active hostilities . John Brown , an agent of the Boston Committee of Correspondence , worked with Canadian merchant Thomas Walker and other rebel
sympathisers during the winter of 1774 -- 1775 to convince inhabitants to support the actions of the First Continental Congress . However , many of Quebec 's
inhabitants remained neutral , resisting service to either the British or the Americans . Although some Canadians took up arms in support of the rebellion , the
majority remained loyal to the King . French Canadians had been satisfied by the British government 's Quebec Act of 1774 , which offered religious and
linguistic toleration ; in general , they did not sympathize with a rebellion that they saw as being led by Protestants from New England , who were their
commercial rivals and hereditary enemies .
</item 16>

<item 17>
God Save the Queen
Cook Islands ( N.Z. ) Easter Island ( Chile ) French Polynesia ( France ) Guam ( U.S. ) Hawaii ( U.S. ) New Caledonia ( France ) Niue ( N.Z. ) Northern Mariana
Islands ( U.S. ) Pitcairn Islands ( U.K. ) Tokelau ( N.Z. ) United States Minor Outlying Islands ( U.S. ) Wallis and Futuna ( France ) Former anthems Marshall
Islands ( 1977 -- 91 ) Federated States of Micronesia ( 1979 -- 91 ) Canadian royal symbols Royal Arms of Canada Royal standards Great Seal of Canada St.
</item 17>

<item 18>
Quebec Winter Carnival
About Wikipedia
</item 18>

<item 19>
List of national animals
Retrieved 25 June 2011 . Jump up ^ `` The National Symbols '' . Government of Belize . Retrieved 2016 - 11 - 07 . Jump up ^ `` National Animals : The Legendary
, Extinct and Imaginary - 3 of 9 '' . abcnews.go.com . Retrieved 2014 - 10 - 03 . Jump up ^ `` Ten Unusual National Animals That Rival the Unicorn - 5 of 10 ''
. Retrieved 2014 - 10 - 03 . Jump up ^ `` Embassy of Brazil in Washington '' . http://washington.itamaraty.gov.br . Retrieved 2018 - 03 - 17 . External link in
publisher = ( help ) Jump up ^ `` Forestry.gov.kh '' ( PDF ) . Retrieved 2013 - 08 - 29 . Jump up ^ `` National Emblems : The Beaver '' . Canadian Heritage .
2011 . Retrieved 9 July 2011 . ^ Jump up to : `` Official Symbols of Canada '' . Canadian Heritage . 2016 .
</item 19>

<item 20>
Quebec Winter Carnival
Contents ( hide ) 1 Activities and attractions 2 Feasts and restaurants 3 Races and tournaments 4 Gallery 5 References Activities and attractions ( edit ) The
most famous attractions of this winter festival are the night - time and daytime parades led by mascot Bonhomme Carnaval . The parades wind through the upper
city , decorated for the occasion with lights and ice sculptures . Numerous public and private parties , shows and balls are held across the city , some of them
outside in the bitter cold , testimony to the Québécois ' fabled joie de vivre . Other major events include : A masquerade ball with up to 400 participants at
the grand ballroom of the Château Frontenac . The opening and closing ceremonies taking place at the Ice Palace before thousands of participants , Bonhomme and
the mayor of Quebec . Outdoor sport events ( snowboarding , ice canoe , snowshoes , hockey , dog - sledding , etc. , some of them part of World Championship
tournaments ) inside and outside the city . Free outdoor public banquets ( brunch , breakfast , etc . ) . .
</item 20>
=== END ITEM id=b3478374a2af4af6 ===

=== ITEM id=26d30de20d1e9704 ===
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
Hänt Extra
Hänt Extra is a Swedish language weekly celebrity and youth magazine published by Aller Media in Stockholm, Sweden.
</item 1>

<item 2>
Scandinavian folklore
Scandinavian folklore or Nordic folklore is the folklore of Norway, Sweden, Finland, Denmark, Iceland and the Faroe Islands.
</item 2>

<item 3>
Mikawa dialect
The Mikawa dialect (三河弁 , Mikawa-ben ) is a Japanese dialect spoken in eastern half of Aichi Prefecture, former Mikawa Province.

 It is subdivided into western variety centered Okazaki and eastern variety centered Toyohashi.

 The Mikawa dialect is classified into the Gifu-Aichi group of the Tokai-Tosan dialect with the Nagoya dialect spoken in western half of Aichi Prefecture,
however the Mikawa dialect also closes to dialects spoken in western Shizuoka Prefecture and southern Nagano Prefecture.
</item 3>

<item 4>
Nagoya dialect
The Nagoya dialect (名古屋弁 , Nagoya-ben ) is a Japanese dialect spoken in Nagoya, Aichi Prefecture.

 In a wide sense, Nagoya dialect means the dialect in the western half of the prefecture (formerly part of Owari Province), and in that case, it is also called
Owari dialect (尾張弁 "Owari-ben").

 The dialect spoken in the eastern half of the prefecture (formerly part of Mikawa Province) is different from Nagoya dialect and called Mikawa dialect (三河弁
"Mikawa-ben").
</item 4>

<item 5>
Scoliopus
Scoliopus, or fetid adderstongue, is a genus of plant within the Liliaceae family consisting of two species, "Scoliopus bigelovii" and "S. hallii."

 Both are found in deep shaded forests, primarily in the coastal counties of the western United States from central California to northern Oregon.

 The name ""Scoliopus"" derives from the Greek words "skolios" and "pous", meaning curved foot, a reference to the shape of the pedicel.

 Taxonomists believe that "Scoliopus" is closely related to "Calochortus", "Prosartes", "Streptopus" and "Tricyrtis", which all have creeping rhizomes as well
as styles that divide at the tip.
</item 5>

<item 6>
Gertrud Dahlgren
Gertrud Dahlgren (1931–2009) was a Swedish botanist.

 She was born at Klippan in Scania, and after graduating from university at Helsingborg went to the University of Lund for graduate studies.

 There she obtained her M.Sc.

 in chemistry and biology.

 She was married to fellow botanist Rolf Dahlgren (1932–1987), who was killed in a car accident.

 The couple had three children, Susanna, Helena and Fredrik.

 She died in December 2009 at the age of 78.
</item 6>

<item 7>
Skogsrå
The skogsrå , (Forest Rå), "Skogsfrun" (The Mistress of the Forest), "Skogssnuvan", "Skogsnymfen" (Forest Nymph), "Råndan" (the Rå) or "huldra", was a mythical
creature of the forest, or Rå, in Swedish folklore.
</item 7>

<item 8>
Hakata dialect
Hakata dialect (博多弁 , Hakata-ben ) is a Japanese dialect spoken in Fukuoka city.

 Hakata dialect originated in Hakata commercial district, while a related Fukuoka dialect (福岡弁 , Fukuoka-ben ) was spoken in the central district.

 Hakata dialect has spread throughout the city and its suburbs.

 Most of Japanese regard Hakata dialect as the dialect typical of Fukuoka, so it is sometimes called "Fukuoka-ben".
</item 8>

<item 9>
Ghegs
The Ghegs or Gegs (Albanian: "Gegët" ) are one of two major ethnic subgroups of Albanians (the other being the Tosks) differentiated by their cultural,
linguistic, social and religious characteristics.

 The Ghegs live in Albania (north of the Shkumbin river), Kosovo, Macedonia and Montenegro.

 The name Gheg is derived from the term initially used by Orthodox population of pre-Ottoman Albania for confessional denotation when referring to their
Catholic neighbors who converted to Catholicism to better resist the Orthodox Serbs.

 The Ghegs speak Gheg Albanian, one of the two main dialects of Albanian language.

 The social organization of the Ghegs was traditionally tribal, with several distinct tribal groups of Ghegs.
</item 9>

<item 10>
German Spitz
German Spitz is used to refer to both a breed of dog and category or type of dog.

 Several modern breeds have been developed from the German Spitz, and are either registered as separate breeds or as varieties of German Spitz.

 All the "German Spitz type" dogs are dogs of the Spitz type of German origin.

 The Großspitz, Mittelspitz, and Kleinspitz breeds of "German Spitz type" are also called the German Spitz in English.
</item 10>

<item 11>
Irpinian dialect
The Irpinian dialect, or Irpino, is the dialect spoken in almost all of the comuni in the Province of Avellino in the Italian region of Campania.

 It is a variant of the Neapolitan language but does however differ from pure neapolitan in certain phrases, pronunciation and the use of definite articles.

 The dialect however is heavily influenced by its geographical neighbours.

 For example in the northern area of Avellino, there are some undertones of the accent from Benevento.

 The dialect spoken in Ariano Irpino or the other towns close to the border with Apulia also has a distinct pugliese tone.
</item 11>

<item 12>
Erotikon (1920 film)
Erotikon is a 1920 Swedish romantic comedy film directed by Mauritz Stiller, starring Tora Teje, Karin Molander, Anders de Wahl and Lars Hanson.

 It is based on the 1917 play "A kék róka" by Ferenc Herczeg.

 The story revolves around an entomology professor obsessed with the sexual life of bugs, and his easygoing wife who is courted by two suitors.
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
</item 14>

<item 15>
Spengler Cup
The Spengler Cup is an annual invitational ice hockey tournament held in Davos, Switzerland.

 First held in 1923, the Spengler Cup is often cited as the oldest invitational ice hockey tournament in the world.

 The event is hosted by the Swiss team HC Davos and played each year in Davos, Switzerland, between Christmas (December 25) and New Year's Day.

 Currently, all games are held at Vaillant Arena.
</item 15>

<item 16>
Upper Saxon German
Upper Saxon (German: "Obersächsisch" ) is an East Central German dialect spoken in much of the modern German State of Saxony and in the adjacent parts of
Saxony-Anhalt and Thuringia.

 Though colloquially called "Saxon" ("Sächsisch" ), it is not to be confused with the Low Saxon dialect group in Northern Germany.

 Upper Saxon is closely linked to the Thuringian dialect spoken in the adjacent areas to the west.
</item 16>

<item 17>
Spettekaka
Spettekaka or spettkaka ("spiddekaga" in native Scanian) is a local dessert of the southern parts of Sweden, chiefly in the province of Scania (Skåne) but also
in Halland.

 It is an important part of the Scanian culinary heritage.

 The name means "cake on a spit", and this describes the method of preparation: it is the Swedish variation on the spit cake.
</item 17>

<item 18>
The Saga of Gosta Berling
The Saga of Gosta Berling (Swedish: Gösta Berlings saga ) is a 1924 Swedish romantic drama film directed by Mauritz Stiller and released by AB Svensk
Filmindustri, starring Lars Hanson, Gerda Lundequist and Greta Garbo in her native break-out role on film.

 The film is based on the 1891 debut novel of the same name by the Swedish author and Nobel Prize winner Selma Lagerlöf.

 It is also known as Gosta Berling's Saga, The Story of Gosta Berling and The Atonement of Gosta Berling.
</item 18>

<item 19>
Scanian dialect
Scanian (   ) is a closely related group of South Swedish dialects spoken in the province of Scania in southern Sweden.

 Scanian formed part of the old Scandinavian dialect continuum and are by most historical linguists considered to be an East Danish dialect group, but due to
the modern-era influence from Standard Swedish in the region and because traditional dialectology in the Scandinavian countries normally has not considered
isoglosses that cut across state borders, the Scanian dialects have normally been treated as a South Swedish dialect group in Swedish dialect research.

 However, many of the early Scandinavian linguists, including Adolf Noreen and G. Sjöstedt, classified it as "South Scandinavian", and some linguists, such as
Elias Wessén, also considered Old Scanian a separate language, classified apart from both Old Danish and Old Swedish.
</item 19>

<item 20>
Henrik Dorsin
Per "Henrik" Dorsin (born 20 November 1977) is a Swedish actor, comedian, singer and revue-artist.

 Dorsin started his career as an extra in the 1995 film Vinterviken.

 He started his television career in the satire-show Detta har hänt in 1998.

 He then worked as a revue-artist and dramatist, he produced the revue Slängar av sleven, and has participated in shows with the theater group Stockholms
blodbad.

 He also worked with the SVT entertainment show Säpop, and he has been part of the TV4 comedy show "Parlamentet".

 In 2007 he won the Karamelodiktstipendiet by Povel Ramel.

 In 2014 Dorsin toured with the comedy play "Henrik Dorsin - näktergalen från Holavedsvägen".

 And since 2014 Dorsin runs the theater Scalateatern in Stockholm.
</item 20>
=== END ITEM id=26d30de20d1e9704 ===

=== ITEM id=69914b51500c9b2b ===
Gold sentences and facts:
Sentence 0: Corn Ranch is a spaceport in the West Texas town of Van Horn, Texas, where flight tests of the New Shepard are carried out by Blue Origin.
  Fact 0.0: Corn Ranch is a spaceport.
  Fact 0.1: Corn Ranch is located in the West Texas town of Van Horn, Texas.
  Fact 0.2: Flight tests of the New Shepard are carried out at Corn Ranch.
  Fact 0.3: Flight tests of the New Shepard are carried out by Blue Origin.
Sentence 1: Blue Origin is an American privately funded aerospace manufacturer and spaceflight services company set up by Amazon.com founder Jeff Bezos with its headquarters in Kent, Washington.
  Fact 1.0: Blue Origin is an American privately funded aerospace manufacturer.
  Fact 1.1: Blue Origin is a spaceflight services company.
  Fact 1.2: Blue Origin was set up by Amazon.com founder Jeff Bezos.
  Fact 1.3: Blue Origin has its headquarters in Kent, Washington.

Retrieved items:
<item 1>
GoJet Airlines
GoJet Airlines LLC is a company headquartered in Bridgeton, Missouri, United States.

 Wholly owned by Trans States Holdings, it has 1670 employees.

 It operates commuter feeder services under the United Express and Delta Connection names.

 Go Jet Airlines has crew bases at Lambert-Saint Louis International Airport, O'Hare International Airport, Denver International Airport, and Raleigh-Durham
International Airport.

 Flights are currently operated out of United's hubs at O'Hare International Airport and Denver International Airport, as well as Lambert-Saint Louis
International Airport.

 GoJet's Delta Connection flights currently operate out of Lambert-Saint Louis International Airport , Detroit Metropolitan Airport and Raleigh-Durham
International Airport.

 Its call sign "Lindbergh" is named after aviation pioneer Charles Lindbergh, who flew the "Spirit of St. Louis" solo across the Atlantic Ocean in 1927, the
first person to do so.
</item 1>

<item 2>
Rachel, Nevada
Rachel is a census-designated place (CDP) in Lincoln County, Nevada, United States.

 As of the 2010 census it had a population of 54.

 As the closest habitation to the Nellis Air Force Range and Area 51, Rachel enjoys a modest celebrity, particularly among aviation enthusiasts and UFO hunters.

 North of the town is the Quinn Canyon Range, which has the ghost town of Adaven.
</item 2>

<item 3>
Preston, Wharton County, Texas
Preston is a ghost town in Wharton County in the U.S. state of Texas.

 The one-time settlement was located in the land grant belonging to Old Three Hundred settler John Huff near an important north-south trail.

 During the early years of the Republic of Texas lots were sold and a town took shape.

 Postal service began in 1839 and ceased in 1857.

 The only evidence that a town existed is an old cemetery near Farm to Market Road 1096 (FM 1096) south of Iago.
</item 3>

<item 4>
The profiles cover NASA computer scientist Annie Easley and space espresso: ISSpresso’s first in-space coffee, brewed by Samantha Cristoforetti in 2015. They
describe astrophysicist Jean-Loup Puget; missions Soyuz TM-7/T-6 and French astronaut Jean-Loup Chrétien; Patrick Baudry; Project Highwater; Apollo 7;
SpaceShipOne’s first privately funded human spaceflight; the Soyuz rocket; Lockheed test pilot John Christiansen
</item 4>

<item 5>
H-T Ranch
H-T Ranch is a historic ranch complex 10 mi west of Amidon, North Dakota.

 The ranch originally consisted of ten buildings; however, only the ranch house and log barn survive.

 The ranch served as the headquarters of the Little Missouri Cattle Company, which was run by Arthur Clark Hidekoper.

 Hidekober established the ranch in the 1880s, and by the end of the decade, it had become the "most notable" ranch in the area.

 The ranch house, called Shackford, was built in 1896; its uncommon style resembles a bungalow but also borrows from other styles such as the Stick style.

 By 1906, the "Fargo Forum" described the ranch as "the biggest and most important [ranch] in the state" and "one of the largest horse raising outlets in the
world".

 In the same year, Hidekoper sold the 70,000 acre ranch; the sale was the largest land deal in North Dakota history.

 After the sale, a land company reduced the ranch to 5000 acre ; it was later used as a dude ranch in the 1920s.
</item 5>

<item 6>
Blue Origin
Blue Origin is an American privately funded aerospace manufacturer and spaceflight services company set up by Amazon.com founder Jeff Bezos with its
headquarters in Kent, Washington.

 The company is developing technologies to enable private human access to space with the goal to dramatically lower costs and increase reliability.

 Blue Origin is employing an incremental approach from suborbital to orbital flight, with each developmental step building on its prior work.

 The company motto is ""Gradatim Ferociter"", Latin for "Step by Step, Ferociously".

 Blue Origin is developing a variety of technologies, with a focus on rocket-powered Vertical Takeoff and Vertical Landing (VTVL) vehicles for access to
suborbital and orbital space.

 The company's name refers to the blue planet, Earth, as the point of origin.
</item 6>

<item 7>
Register Cliff, Wyoming, was an Oregon Trail landmark where emigrants carved names; roughly 500,000 used western trails from 1843–1869. Lafayette Regional
Airport serves Lafayette, Louisiana. Northern California TRACON manages regional air traffic, including major Bay Area and Sacramento airports. Blue Origin
tests New Shepard at Corn Ranch, Texas. Nevada’s Groom Lake is a dry lake and Area 51 runway site; nearby Rachel is known for UFO tourism, and Groom Range rises
to
</item 7>

<item 8>
Tonopah Test Range
Tonopah Test Range (TTR), is a restricted military installation located about 30 mi southeast of Tonopah, Nevada.

 It is part of the northern fringe of the Nellis Range, measuring 625 sqmi .

 Tonopah Test Range is located about 70 mi northwest of Groom Dry Lake, the home of the Area 51 facility.

 Like the Groom Lake facility, Tonopah is a site of interest to conspiracy theorists, mostly for its use of experimental and classified aircraft.

 As such, it is not the focus of alien enthusiasts, unlike its neighbor.

 It is currently used for nuclear weapons stockpile reliability testing, research and development of fusing and firing systems, and testing nuclear weapon
delivery systems.

 The airspace comprises restricted area R-4809 of the Nevada Test and Training Range and is often used for military training.
</item 8>

<item 9>
Texas Air &amp; Space Museum
The Texas Air & Space Museum is an aviation museum located near Rick Husband Amarillo International Airport in Amarillo, Texas.

 The museum displays civilian and military aircraft as well as a wide range of air and space artifacts.
</item 9>

<item 10>
Northern California TRACON
Northern California TRACON (NCT) (Terminal Radar Approach Control), or NorCal TRACON for short, is an air traffic control facility that provides safety alerts,
separation, and sequencing of air traffic arriving, departing, and transiting the airspace and airports in Northern California.

 Located in Rancho Cordova near Sacramento, NCT controls airspace over 19000 square miles, and serves Reno International Airport, Sacramento International
Airport, San Jose International Airport, Oakland International Airport, and San Francisco International Airport, plus 19 other smaller airports with air traffic
control towers.

 NCT is the 3rd busiest TRACON in America.

 NorCal TRACON is the step between local control (in an airport's control tower) and Air Route Traffic Control Center (ARTCC), in this case, Oakland Center
(ICAO code: ZOA).

 San Francisco International Airport is the 2nd largest airport in California and the largest airport serving Northern California.
</item 10>

<item 11>
SyberJet Aircraft
SyberJet Aircraft is the manufacturer of the SJ30 light business jet.

 The company's headquarters is in Cedar City, Utah adjacent to the Cedar City Regional Airport with additional engineering offices and manufacturing, service,
repair and fatigue test facilities near and on the San Antonio International Airport in San Antonio, Texas.
</item 11>

<item 12>
KKBN
KKBN (93.5 FM) The Cabin a radio station since 1986 broadcasting a Country music format since March 2000.

 Licensed to Twain Harte, California, United States, the station serves the greater Mother Lode area comprising Tuolumne and Calaveras Counties with a combined
population of approximately 110,000.

 The station is currently owned by Clarke Broadcasting Corporation.
</item 12>

<item 13>
The entries describe U.S. and Saudi airports and authorities: Atlanta South (formerly Tara Field); remote Yakutat, served through Essential Air Service;
Wilmington, NC; Pennsylvania’s SARAA, overseeing four airports; Ta’if, a regional airport with international flights; Raleigh Exec, a reliever; Texarkana,
serving general aviation and American Eagle; Pensacola, despite its name, without direct international flights; Wilmington, Delaware; Columbus (formerly Port
Columbus); Amarillo, renamed for
</item 13>

<item 14>
Grand Sky
Grand Sky is an UAS (unmanned aerial systems)-specific business and aviation park located at Grand Forks Air Force Base near Grand Forks, North Dakota.

 A groundbreaking for the development was held in September 2015, making it the first UAS business and aviation park in the U.S.

 The park consists of 217 acres and includes access to the Grand Forks Air Force Base runway for large UAS flights.
</item 14>

<item 15>
Rick Husband Amarillo International Airport
Rick Husband Amarillo International Airport (IATA: AMA, ICAO: KAMA, FAA LID: AMA) is a public airport six miles (10 km) east of downtown Amarillo, in Potter and
Randall Counties, Texas, United States.

 The airport was renamed in 2003 after NASA astronaut and Amarillo native Rick Husband, who died in the Space Shuttle "Columbia" disaster in February of that
year.
</item 15>

<item 16>
Corn Ranch
Corn Ranch is a spaceport in the West Texas town of Van Horn, Texas, where flight tests of the New Shepard are carried out by Blue Origin.

 The 165,000-acre (670 km²) land parcel was purchased by Internet billionaire Jeff Bezos.

 The first flight test took place on November 13, 2006 with the goal of providing commercial tourist flights.
</item 16>

<item 17>
M7 Aerospace
M7 Aerospace LP is an aerospace company with its headquarters on the property of San Antonio International Airport in Uptown San Antonio, Texas, United States.
</item 17>

<item 18>
LSO (company)
LSO, formerly Lone Star Overnight, is a regional shipping carrier that focuses on overnight delivery, utilizing both air and ground transportation, to every
address in Texas, southeastern New Mexico and all major metro markets in Oklahoma, Louisiana, Arkansas, Alabama & Tennessee, plus the country of Mexico.

 Headquartered in Austin, Texas, LSO offers hundreds of drop box locations throughout its service area.

 Like its competitors, LSO’s brand distinguishes itself with a signature shade of blue.
</item 18>

<item 19>
RAAF Base Amberley
Amberley was one of only two airfields in Australia (the other being Darwin International Airport) that were listed as a Transoceanic Abort (TOA) landing site
for the Space Shuttle.

 Amberley is currently undergoing a A$64 million dollar re-development program.

 The RAAF has plans to have Amberley operating as its "superbase" with flights of F/A-18F Super Hornets, F-35 Lightning II, KC-30A, C-17 Globemaster.

 No. 35 Squadron (Operating C-27J Spartan) is planned to move to the base from RAAF Base Richmond after it is fully equipped with the C-27J.
</item 19>

<item 20>
Sacramento Republic FC
Sacramento Republic FC is an American professional soccer team based in Sacramento, California.

 It plays in the Western Conference of the United Soccer League.

 Co-founded by Warren Smith and Joe Wagoner in 2012, the team started play in 2014 at Hughes Stadium, a 20,231 seat stadium.

 They moved mid-season to their current home at Papa Murphy's Park.

 Since then, Republic FC won the 2014 USL championship and made the playoffs three times.

 With fan support and attendance, the team prepared an expansion bid for Major League Soccer, which was submitted in January 2017.

 On May 15, 2017, MLS bid proponent Sac Soccer & Entertainment Holdings, led by Kevin Nagle, officially acquired Sacramento Republic FC from President and
Co-Founder Warren Smith.

 The team is working with the city of Sacramento to build a $226 million stadium in the large Railyards urban infill project.
</item 20>
=== END ITEM id=69914b51500c9b2b ===

=== ITEM id=7fd960f7dd80f870 ===
Gold sentences and facts:
Sentence 0: While studying at the University of Michigan, he played with visiting musicians such as Dizzy Gillespie, Miles Davis, Thad Jones and Billy Mitchell, before going on to play with Sonny Stitt, Count Basie and Al McKibbon, Cannonball Adderley, Percy Heath, Philly Joe Jones, Lou Donaldson, Donald Byrd, Kenny Dorham and Zoot Sims.
  Fact 0.0: The musician studied at the University of Michigan.
  Fact 0.1: While studying at the University of Michigan, the musician played with visiting musician Dizzy Gillespie.
  Fact 0.2: While studying at the University of Michigan, the musician played with visiting musician Miles Davis.
  Fact 0.3: While studying at the University of Michigan, the musician played with visiting musician Thad Jones.
  Fact 0.4: While studying at the University of Michigan, the musician played with visiting musician Billy Mitchell.
  Fact 0.5: After that, the musician played with Sonny Stitt, Count Basie and Al McKibbon.
  Fact 0.6: After that, the musician played with Cannonball Adderley, Percy Heath, Philly Joe Jones and Lou Donaldson.
  Fact 0.7: After that, the musician played with Donald Byrd, Kenny Dorham and Zoot Sims.
Sentence 1: Miles Dewey Davis III (May 26, 1926September 28, 1991) was an American jazz trumpeter, bandleader, and composer.
  Fact 1.0: Miles Dewey Davis III was born on May 26, 1926.
  Fact 1.1: Miles Dewey Davis III died on September 28, 1991.
  Fact 1.2: Miles Dewey Davis III was an American jazz trumpeter.
  Fact 1.3: Miles Dewey Davis III was an American jazz bandleader.
  Fact 1.4: Miles Dewey Davis III was an American jazz composer.

Retrieved items:
<item 1>
George A. Smith
George Albert Smith (June 26, 1817 – September 1, 1875) (known throughout his life as George A. Smith) was an early leader in the Latter-day Saint movement.

 He served in the Quorum of the Twelve Apostles and as a member of the First Presidency of The Church of Jesus Christ of Latter-day Saints (LDS Church).
</item 1>

<item 2>
The Impeccable Mr. Wilson
The Impeccable Mr. Wilson is an album by American jazz pianist Teddy Wilson featuring performances recorded in 1956 for the Norgran label.
</item 2>

<item 3>
One O'Clock Jump
"One O'Clock Jump" is a jazz standard, a 12-bar blues instrumental, written by Count Basie in 1937.

 The melody derived from band members' riffs--Basie rarely wrote down musical ideas, so Eddie Durham and Buster Smith helped him crystallize his ideas.

 The original 1937 recording of the tune by Basie and his band is noted for the saxophone work of Herschel Evans and Lester Young, trumpet by Buck Clayton,
Walter Page on bass and Basie himself on piano.
</item 3>

<item 4>
Fred Hersch
Fred Hersch (born October 21, 1955) is an American jazz pianist and educator.

 He has performed solo and led his own groups, including the Pocket Orchestra consisting of piano, trumpet, voice, and percussion.

 He was the first person to play weeklong engagements as a solo pianist at the Village Vanguard in New York City.

 He has recorded more than 70 of his jazz compositions.

 Hersch has been nominated for several Grammy Awards, and, as of December 2014, had been on the Jazz Studies faculty of the New England Conservatory since 1980
(with breaks).
</item 4>

<item 5>
George Albert Smith
George Albert Smith Sr. (April 4, 1870 – April 4, 1951) was an American religious leader who served as the eighth president of The Church of Jesus Christ of
Latter-day Saints (LDS Church).
</item 5>

<item 6>
Louis Smith (gymnast)
Louis Antoine Smith, MBE (born 22 April 1989) is a British artistic gymnast.

 He received a bronze medal and a silver medal on the pommel horse at the 2008 Beijing Olympics and the 2012 London Olympics respectively, with the former
marking the first time a British gymnast had placed in an Olympic event since 1928.

 He followed this up with a second consecutive silver medal on the pommel horse at the 2016 Rio Olympics, finishing behind teammate Max Whitlock.

 Smith was part of the Great Britain team that took the bronze in the men's artistic team all-around at the 2012 London Olympics.

 He is the only British gymnast to win Olympic medals in three separate Games.

 In 2015 he became the European champion on Pommel Horse.
</item 6>

<item 7>
Thad Jones
Thaddeus Joseph Jones (March 28, 1923 – August 20, 1986) was an American jazz trumpeter, composer, and bandleader who has been called "one of the all-time
greatest jazz trumpet soloists."
</item 7>

<item 8>
Louis Smith (musician)
While studying at the University of Michigan, he played with visiting musicians such as Dizzy Gillespie, Miles Davis, Thad Jones and Billy Mitchell, before
going on to play with Sonny Stitt, Count Basie and Al McKibbon, Cannonball Adderley, Percy Heath, Philly Joe Jones, Lou Donaldson, Donald Byrd, Kenny Dorham and
Zoot Sims.
</item 8>

<item 9>
Things Ain't What They Used to Be
In 1941 there was a strike against the American Society of Composers, Authors and Publishers, of which Duke Ellington was a member.

 Because of the strike he could not air his songs on the radio.

 Instead, he used songs written by his son Mercer and pianist Billy Strayhorn.

 Strayhorn's compositions of this time include "Take the 'A' Train", "Chelsea Bridge" and "Day Dream", and Mercer wrote "Things Ain't What They Used to Be",
"Blue Serge" and "Moon Mist".
</item 9>

<item 10>
Charles Brown (musician)
Tony Russell "Charles" Brown (September 13, 1922 – January 21, 1999) was an American blues singer and pianist whose soft-toned, slow-paced blues-club style
influenced blues performance in the 1940s and 1950s.

 He had several hit recordings, including "Driftin' Blues" and "Merry Christmas Baby".
</item 10>

<item 11>
Marty Marsala
Marty Marsala (2 April 1909 – 27 April 1975) was an American jazz trumpeter born in Chicago, perhaps best known for working from 1926-1946 with his brother Joe
Marsala in a big band in New York City and Chicago.

 He had also toured with various artists, such as Chico Marx and Miff Mole, to name a few.

 During the 1940s Marsala was a celebrated West Coast jazz trumpeter, commuting back and forth from Chicago to San Francisco frequently.

 In various club settings Marsala shared stages with Earl Hines and Sidney Bechet.
</item 11>

<item 12>
Miles Davis
Miles Dewey Davis III (May 26, 1926September 28, 1991) was an American jazz trumpeter, bandleader, and composer.

 He is among the most influential and acclaimed figures in the history of jazz and 20th century music.

 Davis adopted a variety of musical directions in his five-decade career which kept him at the forefront of a number of major stylistic developments in jazz.
</item 12>

<item 13>
Collins &amp; Harlan
Collins & Harlan, the team of Arthur Collins and Byron G. Harlan formed a popular comic duet between 1903 and 1926.

 They sang ragtime standards as well as what were known as "Coon songs" – music sung by white performers in a black dialect.

 Their material also employed many other stereotypes of the time including Irishmen and farmers.

 Fellow recording artist Billy Murray nicknamed them "The Half-Ton Duo" as both men were rather overweight.

 Collins and Harlan produced many number one hits with recordings of minstrel songs such as "My Gal Irene", "I Know Dat I'll be Happy Til I Die", "Who Do You
Love?"

 and "Down Among the Sugarcane".

 Their song "That Funny Jas Band from Dixieland", recorded November 8, 1916, is among the first recorded uses of the word "jas" which eventually evolved to
"jass", and to the current spelling "jazz".
</item 13>

<item 14>
Here Comes Louis Smith
Here Comes Louis Smith is the debut album by American trumpeter Louis Smith recorded in 1958 and released on the Blue Note label.

 Originally recorded for the Transition label, the company went out of business shortly afterwards and before the recording could be released.

 The album masters were acquired by Blue Note's Alfred Lion.
</item 14>

<item 15>
Ron Bechet
Ron Bechet is a visual artist who works in the traditional mediums of drawing and painting.

 Bechet was born in New Orleans, LA and currently lives and works in New Orleans, as well.

 He completed his BFA at University of New Orleans in Louisiana , and received an MFA from Yale University School of Art in New Haven, Connecticut.

 Xavier University of Louisiana Department of Art has enlisted him as Chairman for over a decade, and, in addition, Bechet has served as Acting Chairman for the
Department of Fine Arts & Philosophy at Southern University at New Orleans for many years.
</item 15>

<item 16>
Paul Smith (defensive end)
Paul Edward Smith (August 13, 1945 – March 14, 2000) was a collegiate and professional American football defensive end.

 Smith was selected in the 1968 Common Draft by the American Football League's Denver Broncos and played in the National Football League for the Broncos and
Washington Redskins.
</item 16>

<item 17>
Jack Johnson (album)
Jack Johnson, later reissued as A Tribute to Jack Johnson, is a 1971 studio album and soundtrack by American jazz trumpeter, composer, and bandleader Miles
Davis.

 In 1970, Davis was asked by Bill Cayton to record music for his documentary of the same name on the life of boxer Jack Johnson.

 Johnson's saga resonated personally with Davis, who wrote in the album's liner notes of Johnson's mastery as a boxer, his affinity for fast cars, jazz,
clothes, and beautiful women, his unreconstructed blackness, and his threatening image to white men.

 This was the second film score he had composed, after "Ascenseur pour l'échafaud" in 1957.
</item 17>

<item 18>
Don Ellis
Donald Johnson Ellis (July 25, 1934 – December 17, 1978) was an American jazz trumpeter, drummer, composer, and bandleader.

 He is best known for his extensive musical experimentation, particularly in the area of time signatures. Later in his life he worked as a film composer,
contributing a score to 1971's "The French Connection" and 1973's "The Seven-Ups".
</item 18>

<item 19>
Count Basie
William James "Count" Basie (August 21, 1904 – April 26, 1984) was an American jazz pianist, organist, bandleader, and composer.

 His mother taught him to play the piano and he started performing in his teens.

 Dropping out of school, he learned to operate lights for vaudeville and to improvise accompaniment for silent films at a local movie theater in his home town
of Red Bank, New Jersey.

 By age 16, he increasingly played jazz piano at parties, resorts and other venues.

 In 1924, he went to Harlem, where his performing career expanded; he toured with groups to the major jazz cities of Chicago, St. Louis and Kansas City.

 In 1929 he joined Bennie Moten's band in Kansas City, and played with them until Moten's death in 1935.
</item 19>

<item 20>
William Farrar Smith
William Farrar Smith (February 17, 1824 – February 28, 1903), known as ‘Baldy’ Smith, was a Union general in the American Civil War, notable for attracting the
extremes of glory and blame.

 He was praised for his gallantry in the Seven Days Battles and the Battle of Antietam, but was demoted for insubordination after the disastrous defeat at the
Battle of Fredericksburg.

 As chief engineer of the Army of the Cumberland, he achieved recognition by restoring a supply line that saved that army from starvation and surrender, known
the “Cracker Line”, that helped Union troops to success in the Chattanooga Campaign in the autumn of 1863.

 Leading the first operation against Petersburg, Smith’s hesitation, possibly illness-related, cost the Union a prime opportunity for a quick end to the war,
and he was relieved of command.
</item 20>
=== END ITEM id=7fd960f7dd80f870 ===

=== ITEM id=ae135f91d4d1bc8e ===
Gold sentences and facts:
Sentence 0: Christopher Haden-Guest, 5th Baron Haden-Guest (born February 5, 1948), simply known as Christopher Guest, is an English-American screenwriter, composer, musician, director, actor, and comedian who holds dual British and American citizenship.
  Fact 0.0: Christopher Haden-Guest is the 5th Baron Haden-Guest.
  Fact 0.1: Christopher Haden-Guest was born on February 5, 1948.
  Fact 0.2: Christopher Haden-Guest is simply known as Christopher Guest.
  Fact 0.3: Christopher Guest is an English-American screenwriter.
  Fact 0.4: Christopher Guest is an English-American composer.
  Fact 0.5: Christopher Guest is an English-American musician.
  Fact 0.6: Christopher Guest is an English-American director.
  Fact 0.7: Christopher Guest is an English-American actor.
  Fact 0.8: Christopher Guest is an English-American comedian.
  Fact 0.9: Christopher Guest holds dual British and American citizenship.
Sentence 1:  Guest is most widely known in Hollywood for having written, directed and starred in his series of comedy films shot in mock-documentary (mockumentary) style.
  Fact 1.0: Christopher Guest is most widely known in Hollywood for having written his series of comedy films shot in mock-documentary (mockumentary) style.
  Fact 1.1: Christopher Guest is most widely known in Hollywood for having directed his series of comedy films shot in mock-documentary (mockumentary) style.
  Fact 1.2: Christopher Guest is most widely known in Hollywood for having starred in his series of comedy films shot in mock-documentary (mockumentary) style.
Sentence 2:  He also directed dark comedies, children's movies, and historical pictures.
  Fact 2.0: Christopher Guest directed dark comedies.
  Fact 2.1: Christopher Guest directed children's movies.
  Fact 2.2: Christopher Guest directed historical pictures.

Retrieved items:
<item 1>
Christopher Guest
Christopher Haden-Guest, 5th Baron Haden-Guest (born February 5, 1948), simply known as Christopher Guest, is an English-American screenwriter, composer,
musician, director, actor, and comedian who holds dual British and American citizenship.

 Guest is most widely known in Hollywood for having written, directed and starred in his series of comedy films shot in mock-documentary (mockumentary) style.

 Many scenes and character backgrounds in Guest's films are written and directed, although actors have no rehearsal time and the ensemble improvise scenes while
filming them.

 The series of films began with "This Is Spinal Tap" (directed by Rob Reiner), and continued with "Waiting for Guffman", "Best In Show", "A Mighty Wind", "For
Your Consideration", and "Mascots".
</item 1>

<item 2>
Steve Rash
Steve Rash is an American film director and producer best known for directing such films as "The Buddy Holly Story", "Can't Buy Me Love", "Queens Logic", "" and
"".
</item 2>

<item 3>
Atom Egoyan
Atom Egoyan, {'1': ", '2': ", '3': ", '4': "} (born July 19, 1960) is a Canadian stage and film director, writer and producer.

 Egoyan made his career breakthrough with "Exotica" (1994), a film set primarily in and around the fictional Exotica strip club.

 Egoyan's most critically acclaimed film is the drama "The Sweet Hereafter" (1997), for which he received two Academy Award nominations, and his biggest
commercial success is the erotic thriller "Chloe" (2009).
</item 3>

<item 4>
Welcome, or No Trespassing
Welcome, or No Trespassing (Russian: Добро пожаловать, или Посторонним вход воспрещён , "Dobro pozhalovat, ili Postoronnim vkhod vospreshchyon " ) is a Soviet
movie by Elem Klimov made in 1964.

 It is a satirical comedy about the excessive restrictions that children face during their vacation in a Young Pioneer camp, imposed by their masters.

 Most of the actors are children, while the protagonist is the director Dynin, played by Yevgeniy Yevstigneyev.

 The film was selected to be screened in the Cannes Classics section of the 2015 Cannes Film Festival.
</item 4>

<item 5>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 5>

<item 6>
Kenny Hotz
Kenneth Joel "Kenny" Hotz is a Canadian comedy writer, producer, director, actor and comedian.

 Hotz is a "South Park" consultant and writer, creator/star of the Comedy Central television show "Kenny vs. Spenny", creator and writer of the FX series
"Testees", and the creator/star of "Kenny Hotz's Triumph of the Will".

 He has received numerous awards for his television work— from the Academy of Canadian Cinema & Television the Gemini Awards and the Canadian Comedy Awards—and
is a multiple-time film festival award-winner.

 He is also an award-winning "Vice" contributor and Gulf war photo-journalist.
</item 6>

<item 7>
Elem Klimov
Elem Germanovich Klimov (Russian: Эле́м Ге́рманович Кли́мов ; 9 July 1933 – 26 October 2003) was a Soviet Russian film director.

 He studied at VGIK, and was married to film director Larisa Shepitko.

 Klimov is best known in the West for his final film, 1985's "Come and See" ("Иди и смотри"), which follows a teenage boy in German-occupied Belarus during the
German-Soviet War and is often considered one of the greatest war films ever made.

 He also directed dark comedies, children's movies, and historical pictures.
</item 7>

<item 8>
Lev Kuleshov
Lev Vladimirovich Kuleshov (Russian: Лев Влади́мирович Кулешо́в ; 13 January [O.S. 1 January] 1899 – 29 March 1970) was a Russian and Soviet filmmaker and film
theorist, one of the founders of the world's first film school, the Moscow Film School.

 He was given the title People's Artist of the RSFSR in 1969.

 He was intimately involved in development of the style of film making known as Soviet montage, especially it's psychological underpinning, including the use of
editing and the cut to emotionally influence the audience, a principle known as the Kuleshov effect.

 He also developed the theory of creative geography, which is the use of the action around a cut to connect otherwise disparate settings into a cohesive
narrative.
</item 8>

<item 9>
Stefan Ruzowitzky
Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
</item 9>

<item 10>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 10>

<item 11>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 11>

<item 12>
Ken Kwapis
Kenneth William "Ken" Kwapis (born August 17, 1957) is an American film and television director and screenwriter.

 He specialized in the single-camera sitcom in the 1990s and 2000s and has directed feature films such as "Sesame Street Presents Follow That Bird" (1985), "The
Sisterhood of the Traveling Pants" (2005), and "He's Just Not That into You" (2009).
</item 12>

<item 13>
Howard Rosenman
Howard Rosenman (born February 1, 1945), also known as Zvi Howard Rosenman, is an American producer and motion picture executive.

 He specializes in producing romantic comedy films and documentary films.

 Some of his most popular productions include "Father of the Bride" (1991) starring Steve Martin and Diane Keaton, Joss Whedon's "Buffy the Vampire Slayer"
(1992) and "The Family Man" (2000) starring Nicolas Cage.

 Rosenman's documentary film "" won the Peabody Award and the 1990 Academy Award for Best Documentary Feature; his film "The Celluloid Closet" also won the
Peabody Award.
</item 13>

<item 14>
Wolfgang Becker
Wolfgang Becker (born 22 June 1954) is a German film director and writer.

 He is best known to the international audience for his work "Good Bye Lenin!

" (2003).
</item 14>

<item 15>
Baltasar Kormákur
Baltasar Kormákur Samper (born 27 February 1966) is an Icelandic actor, theater and film director, and film producer.

 He is best known for directing the films "101 Reykjavík", "Hafið", "A Little Trip to Heaven" (starring Julia Stiles and Forest Whitaker), a film based on the
book "Mýrin" "(Jar City)" by Arnaldur Indriðason, "Contraband", "2 Guns" (starring Mark Wahlberg and Denzel Washington) and "Everest".

 His father is the Spanish painter Baltasar Samper and actor Baltasar Breki Samper is his son.
</item 15>

<item 16>
Adventures of a Dentist
Adventures of a Dentist (Russian: Пoхoждения зубногo врача , "Pokhozhdyeniya zubnovo vracha " ) is a 1965 Soviet dark comedy/drama feature film directed by Elem
Klimov on Mosfilm.

 It is currently unavailable on video or DVD for any audience, but is occasionally screened at film festivals.
</item 16>

<item 17>
Vegas Vacation
Vegas Vacation is a 1997 American comedy film directed by Stephen Kessler.

 It is the fourth installment in "National Lampoon"’s "Vacation" film series, and was written by Elisa Bell, based on a story by Bell and Bob Ducsay.

 The film stars Chevy Chase, Beverly D'Angelo and Randy Quaid, with Ethan Embry and Marisol Nichols as Griswold children Rusty and Audrey.

 The film opened at #4 at the box office and grossed over $36.4 million domestically.

 "Vegas Vacation" became the first theatrical "Vacation" film not to carry the National Lampoon label or a screenwriting credit from John Hughes.
</item 17>

<item 18>
Kurt Voss
Kurt Voss (born Kurt Christopher Peter Wössner) is an American film director, screenwriter and musician-songwriter.

 Voss's credits include Will Smith's debut "Where The Day Takes You"; the Justin Theroux, Alyssa Milano and Ice T action film "Below Utopia"; actress Jaime
Pressly's debut feature "", and rock and roll related films including "Down and Out with the Dolls" and "Ghost on The Highway: A Portrait of Jeffrey Lee Pierce
and The Gun Club".
</item 18>

<item 19>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 19>

<item 20>
David Jablin
David Jablin is an award winning comedy producer and director and one of the pioneers of original television programming for Pay Television.

 In 1981 he created and produced the innovative comedy anthology series "Likely Stories" for HBO/Cinemax, which featured the directing debuts of Rob Reiner,
Danny DeVito, Christopher Guest, and Billy Crystal.
</item 20>
=== END ITEM id=ae135f91d4d1bc8e ===
