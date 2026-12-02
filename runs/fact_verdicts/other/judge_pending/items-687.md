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

=== ITEM id=9e59660c3a4efe80 ===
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
Bonhomme is described as a seven - foot - tall , four - hundred pound snowman sporting a red cap , black buttons and a ceinture fléchée . It is traditional to
drink Caribou , a hot alcoholic beverage , to keep warm . The public auction is a fundraising event in aid of the carnival . This auction features many goods
and services donated for silent auction and live auction . Feasts and restaurants ( edit ) The Business Leaders ' Luncheon , organized by the Québec City
Chamber of Commerce . The Calgary Stampede Flap Jack Breakfast . In 2008 , carnival - goers were served by Prime Minister Stephen Harper . The ' Restaurant
Partners ' Campaign is a 179 - day promotion during which Québec City restaurants offer customers a special menu for a fixed price throughout the carnival (
including appetizer , soup , or salad , a main course , and a dessert ) . Races and tournaments ( edit ) A sleigh race in which drivers and their horses take
part in a single - and double - harness race on the Plains of Abraham . An Ice canoe race on the St. Lawrence river .
</item 1>

<item 2>
“God Save the Queen” has been sung in Canada since the late 1700s and, by the mid-20th century, was one of two de facto national anthems alongside “O Canada.”
Its use varied by municipality. The Viceregal Salute combines its opening three lines with the first and last lines of “O Canada.” In 1967, a parliamentary
committee recommended designating it Canada’s Royal Anthem and “O Canada” the national anthem, with official English and French
</item 2>

<item 3>
The references cite Canadian government and Royal Canadian Legion materials on “God Save the Queen,” Alberta’s 2009 Police and Peace Officers’ Memorial Day, the
national flag, the 2009 National Remembrance Day Ceremony, and a Nova Scotia community-engagement partnership fund. Most were retrieved on 5 July 2010; the
Legion item was archived in March 2010.
</item 3>

<item 4>
In Canada, “God Save the Queen” is prescribed as a salute to the monarch and other Canadian Royal Family members, though it may also be used as a hymn or
prayer. For military royal salutes, it is not sung and is shortened to its first three lines while arms are presented. Queen Elizabeth II specified Lieutenant
Colonel Basil H. Brown’s G-major arrangement; pipe bands use the authorized “Mallorca” version. The first verse has also been translated into French.
</item 4>

<item 5>
God Save the Queen
It is sometimes played or sung together with the national anthem , `` O Canada '' , at private and public events organised by groups such as the Government of
Canada , the Royal Canadian Legion , police services , and loyal groups . The governor general and provincial lieutenant governors are accorded the `` Viceregal
Salute '' , comprising the first three lines of `` God Save the Queen '' , followed by the first and last lines of `` O Canada '' . `` God Save the Queen '' has
been sung in Canada since the late 1700s and by the mid 20th century was , along with `` O Canada '' , one of the country 's two de facto national anthems , the
first and last verses of the standard British version being used . By - laws and practices governing the use of either song during public events in
municipalities varied ; in Toronto , `` God Save the Queen '' was employed , while in Montreal it was `` O Canada '' .
</item 5>

<item 6>
God Save the Queen
Ottawa : Queen 's Printer for Canada . p. 2 . ISBN 978 - 1 - 100 - 12739 - 2 . Retrieved 16 January 2011 . Jump up ^ Alberta Police and Peace Officers '
Memorial Day 2009 Order of Service , Queen 's Printer for Alberta , 27 September 2009 access - date = requires url = ( help ) Jump up ^ Department of Canadian
Heritage . `` Ceremonial and Canadian Symbols Promotion > The National Flag of Canada '' . Queen 's Printer for Canada . Retrieved 5 July 2010 . Jump up ^ Royal
Canadian Legion Dominion Command ( 4 November 2009 ) . `` National Remembrance Day Ceremony '' . Royal Canadian Legion . Archived from the original on 12 March
2010 . Retrieved 5 July 2010 . Jump up ^ Department of Veterans Affairs . `` Canada Remembers > Partnering Opportunities > Community Engagement Partnership Fund
> Nova Scotia > Community Engagement Partnership Fund : Nova Scotia '' . Queen 's Printer for Canada . Retrieved 5 July 2010 .
</item 6>

<item 7>
Quebec City’s Winter Carnival, held annually since 1955, features Bonhomme, parades, ice sculptures, winter sports and a souvenir access tag. The passage
chiefly traces Santa Claus from Saint Nicholas, Dutch Sinterklaas, English Father Christmas and European folklore. Poems, Thomas Nast and later writers shaped
his modern North Pole, red-suited image; Coca-Cola popularized but did not invent it. Customs vary worldwide, from gift-givers and helpers to letters, mall
</item 7>

<item 8>
Quebec City’s annual pre-Lenten Winter Carnival has been held yearly since 1955, though celebrations date to 1894. Its mascot, Bonhomme Carnaval—a snowman in a
red cap and sash—leads day and night parades. Events include ice and snow sculptures, an Ice Palace, outdoor parties and banquets, winter sports, sleigh and
ice-canoe races, and a traditional snow bath. A souvenir effigy tag grants access to many activities; Carib
</item 8>

<item 9>
Quebec Winter Carnival
About Wikipedia
</item 9>

<item 10>
Quebec Winter Carnival
Free outdoor public banquets ( brunch , breakfast , etc . ) . . The Canadian , Québécois , International and Student artist snow sculpture contests on the
Plains of Abraham , the main setting of the carnival . The Plains are a public city park and stay open for leisure activities , including snowshoeing and
cross-country skiing trails , during carnival time . Part of the Plains around the Citadel is transformed into an outdoor winter amusement park with various
family - themed activities , including the display of the three main snow - sculpting contests ( Canada 's provinces , Quebec 's regions , International ) and
the traditional bikini snow bath event ( bain de neige ) Outdoor dance parties are held at the Ice Palaces . Kiosks and other outlets in the city sell the
Bonhomme effigy tag that grants admission into most of the events , although some are free outside the main site . Most commercial main streets are decorated
and some bars and restaurants set up a winter patio in front of their establishments . Bonhomme -- short for bonhomme de neige ( `` snowman '' ) is the official
ambassador of the festivities , the castle lord of the Ice Palace .
</item 10>

<item 11>
Before the Revolution, rebel agents sought support in Quebec, but most inhabitants stayed neutral or loyal to Britain. French Canadians generally supported the
1774 Quebec Act’s religious and linguistic protections and viewed the rebellion as a Protestant New Englanders’ cause. Of 46,000 Loyalists who migrated to
Canada, about 10,000 settled in Quebec, especially present-day Ontario; others went to Nova Scotia and Prince Edward Island. In 1789, Governor Lord Dorchester
authorized “U.E.”
</item 11>

<item 12>
Quebec Winter Carnival
An Ice canoe race on the St. Lawrence river . The Québec International Pee - Wee Hockey Tournament ( not officially part of the carnival program since 1977 ) .
The Snowboard World Cup in Quebec City ( not part of the carnival official program ) . Also not part of the official program but worth a visit or a stay , the
Quebec City Ice Hotel is open every year from early January to late March with its bar , nightclub , exhibition galleries and ceremonial chapel . Gallery ( edit
) Ice sculpture ( 2005 ) Family venue ( 2006 ) Ice Palace ( 2009 ) Parade in Montreal ( 2011 ) Canoe race ( 2011 ) Ice Palace ( 2011 ) Toboggan at Terrasse
Dufferin References ( edit ) Jump up ^ Daniel Shafto ( 1 January 2009 ) . Carnival . Infobase Publishing . p. 80 . ISBN 978 - 1 - 4381 - 2660 - 9 . Jump up ^
Hilary Davidson ; Paul Karr ; Herbert Bailey Livesey ; Bill McRae ; Donald Olson ( 14 August 2006 ) .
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
Queen 's Printer for Canada . Retrieved 5 July 2010 . Jump up ^ Remembrance Day ( PDF ) , Vancouver Board of Parks and Recreation , 11 November 2009 , archived
from the original ( PDF ) on 7 July 2011 , retrieved 5 July 2010 Jump up ^ `` Honours and Salutes '' . Queen 's Printer for Canada . Retrieved 4 March 2017 . ^
Jump up to : Bélanger , Claude . `` The Quebec History Encyclopedia '' . In Marianopolis College . National Anthem of Canada . Montreal : Marianopolis College .
Retrieved 5 July 2010 . ^ Jump up to : Department of Canadian Heritage . `` National Anthem : O Canada > Parliamentary Action '' . Queen 's Printer for Canada .
Retrieved 29 June 2010 . ^ Jump up to : Department of National Defence ( 1 April 1999 ) , The Honours , Flags and Heritage Structure of the Canadian Forces (
PDF ) , Ottawa : Queen 's Printer for Canada , p.
</item 14>

<item 15>
God Save the Queen
Jump up ^ MacLeod 2008 , pp. 54 , I ^ Jump up to : Kallmann , Helmut , `` The Canadian Encyclopedia '' , in Marsh , James Harley , Encyclopedia of Music in
Canada > Musical Genres > National and royal anthems , Toronto : Historica Foundation of Canada , archived from the original on 10 October 2011 , retrieved 25
June 2010 Jump up ^ Office of the Lieutenant Governor of Nova Scotia . `` History of the Lieutenant Governor > Royal Salute > Royal Salute ( Formerly known as
the Vice-Regal Salute ) '' . Queen 's Printer for Nova Scotia . Archived from the original on 30 April 2010 . Retrieved 25 June 2010 . Jump up ^ Hoiberg , Dale
( ed . ) , `` Encyclopædia Britannica '' , O Canada , Toronto : Encyclopædia Britannica , Inc. , retrieved 25 June 2010 Jump up ^ Citizenship and Immigration
Canada ( 2009 ) . Discover Canada ( PDF ) . Ottawa : Queen 's Printer for Canada . p. 2 .
</item 15>

<item 16>
Quebec Winter Carnival
Frommer 's Canada : With the best hiking & outdoor adventures . John Wiley & Sons . p. 300 . ISBN 978 - 0 - 470 - 04457 - 5 . Jump up ^
https://www.theglobeandmail.com/life/travel/activities-and-interests/the-snowman-behind-the-legend-get-to-know-quebecs-beloved-bonhomme/article37716316/ Quebec
Winter Carnaval virtual tour in panoramic photography Tornoipee-wee.qc.ca Fissnowboard.com Icehotel-canada.com Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Quebec_Winter_Carnival&oldid=822352977 '' Categories : Tourist attractions in Quebec City Festivals in Quebec City
Winter festivals in Canada Mardi Gras 1894 establishments in Quebec Hidden categories : Articles needing additional references from January 2018 All articles
needing additional references Quebec articles missing geocoordinate data All articles needing coordinates Talk Contents About Wikipedia Deutsch Español Français
한국어 日本 語 Português Svenska Edit links This page was last edited on 25 January 2018 , at 21 : 54 .
</item 16>

<item 17>
Loyalist (American Revolution)
Of the 46,000 who went to Canada , 10,000 went to Quebec , especially what is now modern - day Ontario , the rest to Nova Scotia and PEI . Realizing the
importance of some type of consideration , on November 9 , 1789 , Lord Dorchester , the governor of Quebec , declared that it was his wish to `` put the mark of
Honour upon the Families who had adhered to the Unity of the Empire . '' As a result of Dorchester 's statement , the printed militia rolls carried the notation
: Those Loyalists who have adhered to the Unity of the Empire , and joined the Royal Standard before the Treaty of Separation in the year 1783 , and all their
Children and their Descendants by either sex , are to be distinguished by the following Capitals , affixed to their names : U.E. Alluding to their great
principle The Unity of the Empire . The postnominals `` U.E. '' are rarely seen today , but the influence of the Loyalists on the evolution of Canada remains .
</item 17>

<item 18>
Quebec Winter Carnival
Contents ( hide ) 1 Activities and attractions 2 Feasts and restaurants 3 Races and tournaments 4 Gallery 5 References Activities and attractions ( edit ) The
most famous attractions of this winter festival are the night - time and daytime parades led by mascot Bonhomme Carnaval . The parades wind through the upper
city , decorated for the occasion with lights and ice sculptures . Numerous public and private parties , shows and balls are held across the city , some of them
outside in the bitter cold , testimony to the Québécois ' fabled joie de vivre . Other major events include : A masquerade ball with up to 400 participants at
the grand ballroom of the Château Frontenac . The opening and closing ceremonies taking place at the Ice Palace before thousands of participants , Bonhomme and
the mayor of Quebec . Outdoor sport events ( snowboarding , ice canoe , snowshoes , hockey , dog - sledding , etc. , some of them part of World Championship
tournaments ) inside and outside the city . Free outdoor public banquets ( brunch , breakfast , etc . ) . .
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
Quebec winter carnival - wikipedia Quebec winter carnival Jump to : navigation , search This article needs additional citations for verification . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2018 ) ( Learn how and when to
remove this template message ) Quebec Winter Carnival Carnaval de Québec Bonhomme Carnaval in 2011 Genre Festival Begins End of January Ends Mid February
Frequency Annually Location ( s ) Quebec City Country Canada Website Carnaval de Québec The Quebec Winter Carnival or the Carnaval de Québec is a pre-Lenten
festival held in Quebec City . After being held intermittently since 1894 , the Carnaval de Québec has been celebrated annually since 1955 . That year Bonhomme
Carnaval , the mascot of the festival , made his first appearance . Up to one million people attended the Carnaval de Québec in 2006 making it the largest
winter festival in the world .
</item 20>
=== END ITEM id=9e59660c3a4efe80 ===

=== ITEM id=74a91b178e03a259 ===
Gold sentences and facts:
Sentence 0: The military convention between Bulgaria and the Central Powers laid down the general plan for its campaign against the Kingdom of Serbia . It severely limited the control of the Bulgarian High Command over the Bulgarian 1st Army , which was designated part of a combined German , Bulgarian and Austro - Hungarian force commanded by Field Marshal August von Mackensen . He had recently led the German and Austro - Hungarian armies in the highly successful and victorious Gorlice -- Tarnów Offensive of the Central Powers against the Russian army on the Eastern Front . His army group was created specifically to wage war against the Serbian army in the pre-1913 borders of the country ( `` Old Serbia '' ) , to defeat it wherever it found it and to open the land route between Hungary and Bulgaria . As commander , Mackensen acted independently and received his directives only from the German High Command . However , the field marshal 's orders to his Bulgarian forces had to be relayed to the commander of the 1st Army by the Bulgarian General Staff , which left room for the latter to intervene when needed . According to the convention , the Bulgarian commander - in - chief retained full and direct control over the Bulgarian 2nd Army and its operations in Vardar Macedonia .
  Fact 0.0: The military convention between Bulgaria and the Central Powers laid down the general plan for Bulgaria's campaign against the Kingdom of Serbia.
  Fact 0.1: The military convention severely limited the control of the Bulgarian High Command over the Bulgarian 1st Army.
  Fact 0.2: The Bulgarian 1st Army was designated part of a combined German, Bulgarian and Austro-Hungarian force.
  Fact 0.3: The combined force was commanded by Field Marshal August von Mackensen.
  Fact 0.4: Mackensen had recently led the German and Austro-Hungarian armies in the highly successful and victorious Gorlice-Tarnów Offensive of the Central Powers against the Russian army on the Eastern Front.
  Fact 0.5: Mackensen's army group was created specifically to wage war against the Serbian army in the pre-1913 borders of the country ('Old Serbia').
  Fact 0.6: Mackensen's army group was created to defeat the Serbian army wherever it found it.
  Fact 0.7: Mackensen's army group was created to open the land route between Hungary and Bulgaria.
  Fact 0.8: As commander, Mackensen acted independently.
  Fact 0.9: Mackensen received his directives only from the German High Command.
  Fact 0.10: The field marshal's orders to his Bulgarian forces had to be relayed to the commander of the 1st Army by the Bulgarian General Staff.
  Fact 0.11: The relay of orders through the Bulgarian General Staff left room for the Bulgarian General Staff to intervene when needed.
  Fact 0.12: According to the convention, the Bulgarian commander-in-chief retained full and direct control over the Bulgarian 2nd Army.
  Fact 0.13: According to the convention, the Bulgarian commander-in-chief retained full and direct control over the 2nd Army's operations in Vardar Macedonia.

Retrieved items:
<item 1>
Bulgaria during World War I
The forces , under the overall command of Field Marshal Mackensen , were deployed in the German 11th Army , with 7 German divisions led by General Max von
Gallwitz , and the Austro - Hungarian 3rd Army , with 4 Austro - Hungarian and 3 German divisions led by General Hermann Kövess von Kövessháza . On 6 October
1915 , Mackensen opened the offensive , as scheduled , with a powerful artillery barrage along the Sava -- Danube front and on the next day , the main body of
his forces crossed the rivers . According to the convention , Bulgaria was obliged to move against Serbia within five days of the German and Austo - Hungarian
attack , but owing to a delay in the concentration of some of the forces needed , the schedule could not be kept . The Serbians were surprised by Bulgarian
inactivity and were forced to begin shifting part of their forces from the Bulgarian border to face the Germans and Austro - Hungarians to the north , which
eventually allowed their eastern neighbors to finish their preparations undisturbed . The Bulgarians deployed two field armies with a combined strength of
almost 300,000 men .
</item 1>

<item 2>
Bulgaria during World War I
The failure of Russian diplomacy , and the Entente Cordiale among Russia , France , and Great Britain that stood behind it , was a victory for Austria - Hungary
, which sought to undermine the unity between the Balkan countries . In June , the new Bulgarian government was asked by the Bulgarian General Staff to either
take aggressive action or order demobilization within 10 days . The senior Bulgarian commanders were concerned by the new alliance between Serbia and Greece and
the growing restlessness in the army , which had been in the field since September 1912 . Danev was preparing to leave for Russia where a new attempt to solve
the problem was made by Tsar Ferdinand and General Mihail Savov , who decided to make a demonstration to Serbia , Greece and the Entente by ordering two of the
Bulgarian armies to attack and consolidate their positions in Macedonia on 16 June . Mote than a day later , Danev ordered Savov to stop the fighting and the
latter obeyed , despite orders for the continuation of the attack given to him by the tsar . The Serbians and Greeks , however , were not willing to let this
opportunity pass and declared war on Bulgaria .
</item 2>

<item 3>
Bulgaria during World War I
In reality , it hardly differed from the offer the Allies presented in May . Once again the promises lacked a clear guarantee that Serbia would cede the desired
lands and there was not even a mention of Southern Dobrudja . In the eyes of the Bulgarians , this was a manifestation of Entente helplessness in the face of
the conflicting ambitions of its smaller Balkan allies . The diplomatic positions of the Central Powers in Sofia were strengthened immensely , forcing the
Bulgarian tsar and prime minister to assume a course towards a final alignment of the country to the side of the Central Powers . In August , a Bulgarian
military mission led by Colonel Petar Ganchev , a former military attaché in Berlin , was dispatched to Germany to work out the details for a military
convention . Almost at the same time , the Minister of War Lieutenant General Ivan Fichev resigned and was replaced as minister by the pro-German Major General
Nikola Zhekov . Radoslavov also entered into talks with the Ottoman Empire , trying to gain concessions in exchange for Bulgarian benevolent neutrality .
</item 3>

<item 4>
Bulgaria during World War I
Strategic geographic location and a strong military establishment made the country a desired ally for both warring coalitions , but Bulgaria 's regional
aspirations were difficult to satisfy because they included territorial claims against four Balkan countries . As the war progressed , the Central Powers of
Austria - Hungary and the German Empire found themselves in a better position to fulfil Bulgarian demands and persuaded the country to join their cause in
September 1915 . Though the smallest member of the Central Powers in area and in population , Bulgaria made vital contributions to their common war effort . Its
entry to the war heralded the defeat of Serbia , thwarted the foreign - policy goals of Romania , and ensured the continuation of the Ottoman war effort by
providing a geographical conduit for material assistance from Germany to Istanbul . Though the Balkan theatre of the war saw successful campaigns of rapid
movement in 1915 and 1916 , the conflict degraded into a state of attritional trench warfare on both the Northern and the Southern Bulgarian Fronts after most
Bulgarian territorial aspirations had been satisfied . This period of the war substantially weakened the Bulgarian economy , created various supply problems and
reduced the health and morale of Bulgarian troops on the front lines .
</item 4>

<item 5>
League of Nations
Race to the Sea First Battle of Ypres 1915 Second Battle of the Masurian Lakes Second Battle of Ypres Battle of Gallipoli Second Battle of Artois Battles of the
Isonzo Gorlice -- Tarnów Offensive Great Retreat Second Battle of Champagne Kosovo Offensive Siege of Kut Battle of Loos 1916 Erzurum Offensive Battle of Verdun
Lake Naroch Offensive Battle of Asiago Battle of Jutland Battle of the Somme first day Brusilov Offensive Baranovichi Offensive Battle of Romani Monastir
Offensive Battle of Transylvania 1917 Capture of Baghdad First Battle of Gaza Zimmermann Telegram Second Battle of Arras Second Battle of the Aisne Kerensky
Offensive Third Battle of Ypres ( Passchendaele ) Battle of Mărășești Battle of Caporetto Southern Palestine Offensive Battle of Cambrai Armistice of Erzincan
1918 Operation Faustschlag Treaty of Brest - Litovsk Spring Offensive Second Battle of the Marne Battle of Baku Hundred Days Offensive Vardar Offensive Battle
of Megiddo Third Transjordan attack Meuse - Argonne Offensive Battle of Vittorio Veneto Battle of Aleppo
</item 5>

<item 6>
Bulgaria during World War I
In addition , Germany and Austria - Hungary guaranteed the Bulgarian government a war loan of 200,000,000 francs and in case the war lasted longer than four
months , they guaranteed an additional supplementary loan . The third documented was concluded at the German Eastern military headquarters in Pless by the Chief
of the German General Staff Erich von Falkenhayn , the Chief of the Austro - Hungarian General Staff Count Franz Conrad von Hötzendorf and the delegate of the
Bulgarian government , Colonel Peter Ganchev . It was a military convention detailing the plan for the final defeat and conquest of Serbia . Germany and Austria
- Hungary were obliged to act against Serbia within thirty days of the signing of the convention , while Bulgaria had to do the same within 35 days of that date
. Germany and Austria - Hungary were to field at least six infantry divisions for the attack , and Bulgaria at least four infantry divisions according to their
established tables and organization . All these forces were to be placed under the command of Generalfeldmarschall August von Mackensen , whose task was `` to
fight the Serbian Army wherever he finds it and to open and insure as soon as possible a land connection between Hungary and Bulgaria '' .
</item 6>

<item 7>
League of Nations
Pacific and South Atlantic Oceans Papeete Madras Penang Cocos Coronel Falkland Islands Más a Tierra Principal participants ( people ) Entente powers Belgium
Brazil China France French Empire Greece Italy Japan Montenegro Portuguese Empire Romania Russia Russian Empire Russian Republic Serbia United Kingdom British
Empire United States Central Powers Germany Austria - Hungary Ottoman Empire Bulgaria Timeline Pre-War conflicts Scramble for Africa ( 1880 -- 1914 ) Russo -
Japanese War ( 1905 ) First Moroccan ( Tangier ) Crisis ( 1905 -- 06 ) Agadir Crisis ( 1911 ) Italo - Turkish War ( 1911 -- 12 ) French conquest of Morocco (
1911 -- 12 ) First Balkan War ( 1912 -- 13 ) Second Balkan War ( 1913 ) Prelude Origins Sarajevo assassination Anti-Serb riots in Sarajevo July Crisis Autumn
1914 Battle of the Frontiers Battle of Cer First Battle of the Marne Siege of Tsingtao Battle of Tannenberg Battle of Galicia Battle of the Masurian Lakes
Battle of Kolubara Battle of Sarikamish Race to the Sea First Battle of Ypres 1915 Second Battle of the Masurian Lakes
</item 7>

<item 8>
Bulgaria during World War I
The build - up of Serbian forces along the Bulgarian border peaked by the first week of October 1915 , when 145 battalions , 25 squadrons and 316 guns were
concentrated and prepared for operations against Bulgaria . These forces represented half the entire Serbian Army of 288 battalions , 40 squadrons and 678 guns
. The plan relied heavily on the support of the Allies , from whom the Serbians expected to draw another 150,000 men for the defense of Vardar Macedonia . The
Serbian government pressed this issue before the governments of the major Entente powers , but was not able to negotiate any commitment on their part . France ,
Britain and Russia were unable and unwilling to dispatch large numbers of troops , and instead felt that Greece , which had a defensive treaty with Serbia ,
should act in case of a Bulgarian attack . Allied inactivity allowed the Central Powers to continue their preparations for the offensive undisturbed . By early
October , however , the Austro - Hungarians were unable to furnish the required minimum of 6 divisions for the attack , so the Germans had to step in with
additional forces .
</item 8>

<item 9>
Bulgaria during World War I
The end of neutrality ( edit ) As 1914 came to an end , Bulgaria remained on the sidelines of World War I. Popular opinion lacked enthusiasm for entering the
conflict and supported the country 's stance of neutrality . At this point , Prime Minister Radoslavov adopted a `` wait and see '' policy while at the same
time he successfully probed the abilities of the warring alliances to satisfy Bulgarian territorial ambitions . A final commitment could be made only when one
of the sides had gained a decisive military advantage and had firmly guaranteed the fulfillment of Bulgarian national ideals . On the battlefields far from
Bulgaria , the war had entered a long period of stalemate with no side appearing to gain the upper hand . On the Western Front in February 1915 , the French
failed to break the German lines at the First Battle of Champagne , while further attempts at the Second Battle of Artois during May also came to an
unsuccessful conclusion . The Germans had decided to focus their efforts on the Eastern Front , where they had considerable success against the Russians in the
Second Battle of the Masurian Lakes in February 1915 , but their gains were largely negated at the Siege of Przemyśl in March .
</item 9>

<item 10>
Bulgaria during World War I
By the middle of December , the entire Kingdom of Serbia was occupied by the armies of the Central Powers and the Allies were pushed back to Salonika by the
Bulgarians . Within two months of its entry into the war Bulgaria , achieved its main war goal : the conquest of Vardar Macedonia . For the duration of military
operations against Serbia and the Entente in 1915 , the Bulgarian Army committed a total of around 424,375 men , while its casualties were held to around 37,000
men . By the end of 1915 , the Central Powers had established firm and unbroken control over a vast territory that stretched from the North Sea to Mesopotamia .
They also drew great political and military dividends from the defeat and occupation of Serbia . Bulgaria conquered almost all the territory it desired ,
Germany gained unrestricted access to the natural resources of Ottoman Asia , the Ottomans received much needed German matériel assistance and Austria - Hungary
secured its southern flank and could completely focus its attention on the Russian and Italian fronts .
</item 10>

<item 11>
Bulgaria during World War I
On 1 September 1915 , the Serbian prime minister agreed to cede about half of the uncontested zone , but he demanded that Serbia should keep most of the land to
the west of the Vardar , including the towns of Prilep , Ohrid and Veles . In return for these territorial concessions , the Allied Powers had to allow Serbia
to absorb Croatia and Slovenia and demand Bulgaria to attack the Ottoman Empire . The Serbian offer was unacceptable , and most of its demands were rejected .
At the same time , the Entente was unaware that the negotiations between Bulgaria and the Central Powers had reached a critical phase . Bulgaria enters the war
( edit ) Serbian territories guaranteed to Bulgaria with the Treaty of Amity and Alliance On 6 September 1915 , Bulgaria formalized its affiliation with the
Central Powers by concluding three separate documents of political and military character . The first document was signed by Prime Minister Radoslavov and the
German ambassador Michaheles in Sofia : the Treaty of Amity and Alliance between the Kingdom of Bulgaria and the German Empire . It consisted of five articles
that were to remain in force for five years .
</item 11>

<item 12>
Bulgaria during World War I
In November , while the decisive Serbian defeat unfolded , the French attempted to exert pressure on the Bulgarian 2nd Army , but were soon forced to halt their
attempts to drive north . The forces of General Maurice Sarrail that consisted of three French and one British division dug in along an 80 - kilometer front
from the river Cherna to Lake Doiran . With the fall of Pristina , Generail Sarrail realized that the Allies could no longer help the Serbians and decided to
begin pulling back his forces to Salonika . The Bulgarian High Command shifted its focus to the Allies in Macedonia and decided that the time was right to go on
the offensive . Several days were lost , however , in scouting , and it was only on 3 December that the 2nd army commenced a general advance . Nonetheless , the
French were able to retreat in good order towards Salonika . They were soon followed by the British , who were defeated at the Battle of Kosturino . On 11
December , the Bulgarian divisions reached the Greek border , where they were ordered to halt and warned repeatedly not to cross .
</item 12>

<item 13>
Bulgaria during World War I
The summer months of 1915 saw a decisive clash between the diplomacy of the Entente and the Central Powers . Marcel Dunan , a young French historian , reporter
for the French press and witness of the critical events , summarized the importance of this period for the entire course of the war by simply naming it the ``
Bulgarian Summer '' of 1915 . Bulgaria 's strategic geographic position and strong army now more than ever could provide a decisive advantage to the side that
managed to win its support . For the Allies , Bulgaria could provide needed support to Serbia , shore up Russia 's defenses , and effectively neutralize the
Ottoman Empire , while it could ensure the defeat of Serbia for the Central Powers , cut off Russia from its allies and open the way to Constantinople , thus
securing the continuous Ottoman war effort . Both sides had promised more or less the fulfillment of Bulgaria 's national aspirations , and the only problem
facing the Bulgarian prime minister was how to secure maximum gains in exchange for minimum commitments . During this time , many Entente and Central Powers
dignitaries were sent to Sofia in an effort to secure Bulgaria 's friendship and support .
</item 13>

<item 14>
League of Nations
Civil War ( 1922 -- 23 ) Aspects Opposition Pacifism Anti-war movement Deployment Schlieffen Plan ( German ) Plan XVII ( French ) Warfare Military engagements
Naval warfare Convoy system Air warfare Cryptography Room 40 Horse use Poison gas Railways Strategic bombing Technology Trench warfare Total war Christmas truce
Last surviving veterans Civilian impact Atrocities Prisoners Casualties Economic history 1918 flu pandemic Destruction of Kalisz Rape of Belgium German
occupation of Belgium German occupation of Luxembourg German occupation of northeastern France Ober Ost Ottoman people Armenian Genocide Assyrian genocide
Pontic Greek genocide Urkun ( Kyrgyzstan ) Blockade of Germany Women Australia Popular culture German prisoners of war in the United States Agreements Partition
of the Ottoman Empire Sykes -- Picot Agreement Agreement of Saint - Jean - de-Maurienne French - Armenian Agreement Damascus Protocol Paris Peace Conference
Venizelos -- Tittoni agreement Treaties Treaty of Brest - Litovsk Treaty of Lausanne Treaty of London Treaty of Neuilly Treaty of St.
</item 14>

<item 15>
Bulgaria during World War I
In accordance with this order , the Bulgarians attacked along the entire front of their 1st Army , quickly driving out the Serbian units and taking control of
the border area . A World War I postcard depicting the meeting of Bulgarian and Hungarian troops at Kladovo Following this easy success , the speed of the
advance was much reduced due to the bad weather , which turned roads into mud , and a dense fog that sometimes limited visibility to 50 meters . In addition ,
the stiffening Serbian resistance and the mountainous character of the area caused the flanks of the 1st Army to halt before the fortresses of Pirot and Zaječar
that were only 15 kilometers from the border . A breakthrough in the centre of the front forced the Serbians to retreat , and the two towns were occupied on 26
October . Despite its smaller size , the Bulgarian 2nd Army achieved much greater success and completed its first objective as early as 16 October by taking the
town of Vranje and severing all railway communications between Serbia and Vardar Macedonia .
</item 15>

<item 16>
Bulgaria during World War I
Austria - Hungary and Bulgaria Bulgarian -- Ottoman convention Mobilization Commanders Bulgaria Nikola Zhekov Kliment Boyadzhiev Dimitar Geshov Georgi Todorov
Ivan Lukov Stefan Nerezov Vladimir Vazov Entente : Serbia : Radomir Putnik Živojin Mišić Stepa Stepanović Petar Bojović Pavle Jurišić Šturm ; France : Maurice
Sarrail Adolphe Guillaumat Louis Franchet d'Espèrey ; United Kingdom : Bryan Mahon George Milne ;
</item 16>

<item 17>
Bulgaria during World War I
The Allied proposals however had been coordinated with neither Serbia nor Greece and provoked fierce protests from those countries . Naturally this left the
Bulgarians with serious doubts about Allied intentions . Radoslavov 's reply was received only on 15 June and although friendly , it asked for further
clarifications and no commitments at all . In addition , the changing military situation also affected Bulgarian opinions as Italy 's entry into the war failed
to break Austria - Hungary , the Russians suffered reverses in Galicia and the Allied landings in the Dardanelles proved less successful than expected . The
Central Powers were aware of the Allied overtures to Bulgaria and only a few days before the Allied proposal of 29 May came up with an offer of their own . The
Austrian and Germans would guarantee both the contested and uncontested zones of Macedonia in exchange for Bulgarian neutrality and if a war with Greece and
Romania resulted , then Bulgaria could expect the lands that it had lost in 1913 . Tsar Ferdinand issued a speedy reply , but at this point he too preferred not
to commit the country to the war .
</item 17>

<item 18>
Bulgaria during World War I
As a result of this delay , the Serbians concentrated greater forces against the Bulgarian 2nd Army , which was the main obstacle sitting between them and the
Allies , but also the greatest threat to their retreat routes leading to Albania . Thus , when the operation started , the Serbians were not only able to resist
the 2nd Army , but also launch a desperate attempt to break through it at Kacanik and reach the Allies . They succeeded in doing so because of the slow advance
of the Austro - German and Bulgarian forces from the north and east due to the bad weather , bad roads and overextended supply lines . Mackensen had even pulled
back most of the 11th Army , leaving only two divisions in the first line , which greatly reduced the already weak will of the German forces to advance rapidly
. Despite this , the exhausted Serbians were not able to break through the northern group of the 2nd Army and retreated .
</item 18>

<item 19>
Bulgaria during World War I
Allied representatives met with the leaders of the Bulgarian opposition parties and also provided generous financial support for opposition newspapers ; they
even attempted to bribe high - ranking government officials . Germany and Austria - Hungary were not willing to remain on the sidelines and dispatched to
Bulgaria Duke John Albert of Mecklenburg , the former ambassador to the Ottoman Empire Hans Freiherr von Wangenheim and Prince Hohenlohe , who openly declared
that after the defeat of Serbia , Bulgaria would assume hegemony of the Balkans . What seized Bulgarian interest the most was indeed the balance of military
power . The situation on the major European fronts was at that time developing markedly in favor of the Central Powers , and while the Allied operation in
Gallipoli turned into a costly stalemate , the Russians were being driven out of Galicia and Poland . Under these circumstances . the Central Powers were hoping
to secure Bulgaria at last . Still , it took Entente diplomacy more than a month to give an answer to Radoslavov 's questions and the reply proved far from
satisfactory . In reality , it hardly differed from the offer the Allies presented in May .
</item 19>

<item 20>
Bulgaria during World War I
The Germans and Austrians then undertook new counterattacks to restore their positions . Finally , in May 1915 , Italy entered the war on the side of the
Entente . Under these circumstances , the military and political value of the neutral Balkan countries increased significantly . The military successes of each
warring side were often a major asset in their diplomatic courtship of Bulgaria . Thus when Przemyśl fell and the Anglo - French landed in the Dardanelles ,
Radoslavov expressed greater interest in negotiations with the Entente . The leading role of Britain in the Gallipoli Campaign of 1915 made it a natural driving
force behind the revival of Entente attempts to acquire Bulgaria as an ally . The British realized that the key to winning Bulgaria was in Vardar Macedonia ,
and they suggested to Sazonov that Serbia should be prepared to cede the uncontested zone in exchange for Austrian territory . The Russian foreign minister
decided to stand behind this proposition , even though he found it rather vague , as long as it could turn Bulgaria against the Ottoman Empire .
</item 20>
=== END ITEM id=74a91b178e03a259 ===

=== ITEM id=1b783d0e9a3b0cf6 ===
Gold sentences and facts:
Sentence 0: US Airways Flight 1549 was an Airbus A320-214 which, three minutes after takeoff from New York City's LaGuardia Airport on January 15, 2009, struck a flock of Canada geese just northeast of the George Washington Bridge and consequently lost all engine power.
  Fact 0.0: US Airways Flight 1549 was an Airbus A320-214.
  Fact 0.1: US Airways Flight 1549 took off from New York City's LaGuardia Airport.
  Fact 0.2: US Airways Flight 1549 took off on January 15, 2009.
  Fact 0.3: US Airways Flight 1549 struck a flock of Canada geese three minutes after takeoff.
  Fact 0.4: The bird strike happened just northeast of the George Washington Bridge.
  Fact 0.5: US Airways Flight 1549 consequently lost all engine power.
Sentence 1:  Unable to reach any airport, pilots Chesley Sullenberger and Jeffrey Skiles glided the plane to a ditching in the Hudson River off Midtown Manhattan.
  Fact 1.0: Pilots could not reach any airport.
  Fact 1.1: Pilots Chesley Sullenberger and Jeffrey Skiles glided the plane to a ditching in the Hudson River.
  Fact 1.2: The Hudson River ditching was off Midtown Manhattan.
Sentence 2: Chesley Burnett "Sully" Sullenberger III (born 1951) is an American retired airline captain celebrated for the January 15, 2009 water landing of US Airways Flight 1549 in the Hudson River off Manhattan after the plane was disabled by striking a flock of Canada geese immediately after takeoff; all 155 people aboard survived.
  Fact 2.0: Chesley Burnett "Sully" Sullenberger III was born in 1951.
  Fact 2.1: Chesley Sullenberger is an American retired airline captain.
  Fact 2.2: Chesley Sullenberger is celebrated for the January 15, 2009 water landing of US Airways Flight 1549 in the Hudson River off Manhattan.
  Fact 2.3: The plane was disabled by striking a flock of Canada geese immediately after takeoff.
  Fact 2.4: All 155 people aboard survived.

Retrieved items:
<item 1>
Michael P. Anderson
Michael Phillip Anderson (December 25, 1959 – February 1, 2003) was a United States Air Force officer and NASA astronaut.

 Anderson and his six fellow crew members were killed in the Space Shuttle "Columbia" disaster when the craft disintegrated during its re-entry into the Earth's
atmosphere.

 Anderson served as the payload commander and lieutenant colonel in charge of science experiments on the Columbia.

 Anderson is a recipient of the Congressional Space Medal of Honor.
</item 1>

<item 2>
1965 Carmel mid-air collision
The 1965 Carmel mid-air collision occurred on December 4, 1965, when Eastern Air Lines Flight 853 (N6218C), a Lockheed Super Constellation en route from Boston
Logan International Airport to Newark International Airport, collided in mid-air with Trans World Airlines Flight 42 (N748TW), a Boeing 707-131B en route from
San Francisco International Airport to John F. Kennedy International Airport, over Carmel, New York, United States.
</item 2>

<item 3>
ALM Flight 980
ALM Antillean Airlines Flight 980 was a flight scheduled to fly from John F. Kennedy International Airport in New York City to Princess Juliana International
Airport in St. Maarten, Netherlands Antilles, on 2 May 1970.

 After several unsuccessful landing attempts, the aircraft's fuel was exhausted and it made a forced water landing (ditching) in the Caribbean Sea 48 km (30 mi)
off St. Croix, with 23 fatalities and 40 survivors.

 The accident is one of a small number of intentional water ditchings of jet airliners.
</item 3>

<item 4>
Atlantic Southeast Airlines Flight 2311
Atlantic Southeast Airlines Flight 2311 was a regularly scheduled commuter flight from Hartsfield–Jackson Atlanta International Airport to Glynco Jetport (since
renamed Brunswick Golden Isles Airport) in Brunswick, Georgia on April 5, 1991.

 The flight, operated using a twin-turboprop Embraer EMB 120 Brasilia, crashed just north of Brunswick while approaching the airport for landing.

 All 23 people aboard the plane were killed, including passengers Sonny Carter and John Tower.

 Four years later, another Embraer Brasilia of ASA crashed in the Georgia countryside in similar circumstances, with nine fatalities.
</item 4>

<item 5>
1948 Northwood mid-air collision
The 1948 Northwood mid-air collision took place on 4 July at 15:03 when a Douglas DC-6 of Scandinavian Airlines System (SAS) and an Avro York C.1 of the Royal
Air Force (RAF) collided in mid-air over Northwood in London, UK.

 All thirty-nine people aboard both aircraft were killed.

 It was SAS's first fatal aviation accident and was at the time the deadliest civilian aviation accident in the UK.

 It is still the deadliest mid-air collision in British history.
</item 5>

<item 6>
1963 Aeroflot Tupolev Tu-124 Neva river ditching
The 1963 Aeroflot Tupolev Tu-124 Neva river ditching was a water landing by a Tupolev Tu-124 of the Soviet state airline "Aeroflot" (Moscow division).

 The aircraft took off from Tallinn-Ülemiste Airport (TLL) at 08:55 on 21 August with 45 passengers and 7 crew on board.

 The aircraft (registration number SSSR-45021) was built in 1962 and was scheduled to fly to Moscow–Vnukovo (VKO) under the command of 27-year-old captain
Victor Mostovoy.

 After takeoff the nose gear did not retract.

 Ground control diverted the flight to Leningrad (LED) – because of fog at Tallinn.
</item 6>

<item 7>
Graph query row:
person: Chesley Sullenberger
aliases: None
connected_entity: Jeffrey Skiles
connection: ['FROM_CHUNK', 'FROM_CHUNK']
</item 7>

<item 8>
US Airways Flight 1549
US Airways Flight 1549 was an Airbus A320-214 which, three minutes after takeoff from New York City's LaGuardia Airport on January 15, 2009, struck a flock of
Canada geese just northeast of the George Washington Bridge and consequently lost all engine power.

 Unable to reach any airport, pilots Chesley Sullenberger and Jeffrey Skiles glided the plane to a ditching in the Hudson River off Midtown Manhattan.

 All 155 people aboard were rescued by nearby boats and there were few serious injuries.
</item 8>

<item 9>
Witmer Stone
Witmer Stone (September 22, 1866 – May 24, 1939) was an American ornithologist, botanist, and mammalogist, and was considered one of the last of the “great
naturalists.”

 Stone is remembered principally as an ornithologist.

 He was president of the American Ornithologists’ Union (AOU) 1920–23, and was editor of the AOU’s periodical "The Auk" 1912–1936.

 He spearheaded the production of the 4th edition of the AOU checklist, published in 1931.

 He worked for over 50 years in the Ornithology Department at the Academy of Natural Sciences of Philadelphia, eventually serving as Director of the
institution.

 Stone was one of the founding members of the Delaware Valley Ornithological Club (DVOC) in 1890 and was actively involved in the organization for the remainder
of his life.

 Stone was one of only two scientists (Joseph Grinnell was the other) to serve as president of both the AOU and the American Society of Mammalogists, and he
co-authored two popular books about mammals.
</item 9>

<item 10>
Chesley Sullenberger
Chesley Burnett "Sully" Sullenberger III (born 1951) is an American retired airline captain celebrated for the January 15, 2009 water landing of US Airways
Flight 1549 in the Hudson River off Manhattan after the plane was disabled by striking a flock of Canada geese immediately after takeoff; all 155 people aboard
survived.

 Sullenberger is an international speaker on airline safety and has helped develop new protocols for airline safety.

 He served as the co-chairman, along with First Officer Jeffrey Skiles, of the EAA's Young Eagles youth introduction-to-aviation program from 2009 to 2013.

 He retired from US Airways after 30 years as a commercial pilot on March 3, 2010.

 In May of the following year, Sullenberger was hired by CBS News as an Aviation and Safety Expert.
</item 10>

<item 11>
Miracle at the New Meadowlands
The Miracle at the New Meadowlands, also called "New Miracle at the New Meadowlands and "Miracle at the Meadowlands II" is the term used by sportscasters and
Philadelphia Eagles fans to refer to an improbable come-from-behind win by the Philadelphia Eagles over rival team the New York Giants at New Meadowlands
Stadium on December 19, 2010.

 The game was a crucial one in the context of the season, played between two divisional rivals in Week 15 of the 2010 NFL season.

 With just under eight minutes to play in the fourth quarter, the Eagles trailed the Giants by 21 points.

 They went on to score four unanswered touchdowns in the final seven minutes and 28 seconds of play, including a punt returned for a touchdown by DeSean Jackson
as time expired.

 Jackson became the first player in NFL history to win a game by scoring on a punt return as time expired.

 The win allowed the Eagles to progress to the 2010 NFL playoffs, where they lost to eventual Super Bowl champion Green Bay.
</item 11>

<item 12>
1955 Cincinnati mid-air collision
The 1955 Cincinnati mid-air collision occurred on January 12, 1955, when a Trans World Airlines Martin 2-0-2 on takeoff from Boone County Airport (now the
Cincinnati/Northern Kentucky International Airport) collided in mid-air with a privately owned Douglas DC-3 that had entered the airport's control space without
proper clearance.

 There were no survivors.
</item 12>

<item 13>
Wayne W. Lambert
Wayne W. Lambert (born 1936) was an Air force Brigadier General (United States).

 He attended the United States Military Academy at West Point, New York, after already having served a year in the US Army.

 Lambert graduated from the Academy in 1959 and was commissioned a 2nd Lieutenant in the USAF that same year.

 He trained as a bomber pilot, receiving his Aviator badge in 1960.

 He has logged over 5,800 flying hours with the US Air Force.

 A seasoned combat veteran, Lambert flew over 225 combat missions in South East Asia as a B-52 crew member.

 He was awarded the Distinguished Flying Cross (United States) and received 10 awards of the Air Medal for his service during the Vietnamese War.

 After serving in a succession of lesser command positions, Lambert was promoted to the rank of Brigadier General in 1983, assuming command of the former
Strategic Air Command’s 7th Air Division, headquartered then at Ramstein Air Base in West Germany, and overseeing SAC operations throughout the European
theater.

 The Brigadier General retired from the US Air Force in 1989.
</item 13>

<item 14>
United Airlines Flight 736
United Airlines Flight 736 was a daily U.S. transcontinental passenger flight operated by United Airlines that crashed on April21, 1958, following a mid-air
collision.

 The aircraft assigned to Flight 736, a Douglas DC-7 airliner carrying 47 persons, was flying at cruise altitude above Clark County, Nevada, en route to a
stopover at Denver, Colorado, when it was struck by a United States Air Force fighter jet crewed by two pilots.

 The collision occurred at 8:30 a.m. in clear weather within a major commercial airway; both aircraft fell out of control from 21000 ft and crashed into
unpopulated desert terrain southwest of Las Vegas, Nevada.
</item 14>

<item 15>
Pan Am Flight 806
Pan Am Flight 806 was an international scheduled flight from Auckland, New Zealand, to Los Angeles, California, with intermediate stops at Pago Pago, American
Samoa and Honolulu, Hawaii.

 On January 30, 1974, the Boeing 707 "Clipper Radiant" crashed on approach to Pago Pago International Airport, killing 87 passengers and ten crew members.
</item 15>

<item 16>
Charles J. Biddle (aviator)
Major Charles John Biddle (13 May 1890 – 22 March 1972) was an American aviator, attorney, and author.

 He was a flying ace during World War I.

 Postwar, he launched a career in law and wrote his memoirs.
</item 16>

<item 17>
Water landing
A water landing is, in the broadest sense, a landing on a body of water.

 Some aircraft such as floatplanes land on water as a matter of course.
</item 17>

<item 18>
John Christiansen
John “Chris” Christiansen (May 1, 1923 － September 12, 1998) was the chief military test pilot for Lockheed California Company for over 30 years.

 He might be most known for having performed Lockheed S-3 Viking's maiden flight on January 21, 1972.

 His assignments also included the initial test flights of Lockheed P-3 Orion.

 Christiansen was born in Oslo, Norway in 1923 and became an American citizen in 1939.

 He later served in the U.S. Navy during World War II and the Korean Conflict.

 He began experimental flying for Lockheed Martin in 1953, and worked there until his retirement in 1984.

 He was a fellow at Society of Experimental Test Pilots.
</item 18>

<item 19>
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
</item 19>

<item 20>
Bird strike
A bird strike—sometimes called birdstrike, bird ingestion (for an engine), bird hit, or bird aircraft strike hazard (BASH)—is a collision between an airborne
animal (usually a bird or bat) and a manmade vehicle, especially an aircraft.

 The term is also used for bird deaths resulting from collisions with structures such as power lines, towers and wind turbines (see Bird-skyscraper collisions
and Towerkill).
</item 20>
=== END ITEM id=1b783d0e9a3b0cf6 ===
