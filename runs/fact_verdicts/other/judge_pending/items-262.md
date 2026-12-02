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

=== ITEM id=1b76425964d7e60d ===
Gold sentences and facts:
Sentence 0: The concept was developed by Georges Auguste Escoffier . This structured team system delegates responsibilities to different individuals who specialize in certain tasks in the kitchen .
  Fact 0.0: The concept was developed by Georges Auguste Escoffier.
  Fact 0.1: The structured team system delegates responsibilities to different individuals.
  Fact 0.2: The individuals who receive delegated responsibilities specialize in certain tasks in the kitchen.

Retrieved items:
<item 1>
Philippe Petit
Office workers , construction crews and policemen cheered him on . Planning ( edit ) Petit conceived his `` coup '' when he was 18 , when he first read about
the proposed construction of the Twin Towers and saw drawings of the project in a magazine , which he read while sitting at a dentist 's office in 1968 . Petit
was seized by the idea of performing there , and began collecting articles on the Towers whenever he could . What was called the `` artistic crime of the
century '' took Petit six years of planning , during which he learned everything he could about the buildings and their construction . In the same period , he
began to perform high wire walking at other famous places . Rigging his wire secretly , he performed as a combination of circus act and public display . In 1971
, he performed his first such walk between the towers of the cathedral of Notre Dame de Paris , while priests were simultaneously being ordained inside the
building . In 1973 , he walked a wire rigged between the two north pylons of the Sydney Harbour Bridge , in Sydney , Australia .
</item 1>

<item 2>
DNA
Archives de Biologie ( in Italian ) . 44 : 519 -- 576 . Jump up ^ Burian R ( 1994 ) . `` Jean Brachet 's Cytochemical Embryology : Connections with the
Renovation of Biology in France ? '' . In Debru C , Gayon J , Picard JF . Les sciences biologiques et médicales en France 1920 - 1950 ( PDF ) . Cahiers pour
I'histoire de la recherche. 2 . Paris : CNRS Editions . pp. 207 -- 220 . Jump up ^ See : Astbury WT , Bell FO ( 1938 ) . `` Some recent developments in the
X-ray study of proteins and related structures '' ( PDF ) . Cold Spring Harbor Symposia on Quantitative Biology . 6 : 109 -- 121 . Archived from the original (
PDF ) on 14 July 2014 . Astbury WT ( 1947 ) . `` X-ray studies of nucleic acids '' . Symposia of the Society for Experimental Biology ( 1 ) : 66 -- 76 .
</item 2>

<item 3>
Brigade de cuisine
Confiseur in larger restaurants , prepares candies and petits fours instead of the pâtissier . Glacier in larger restaurants , prepares frozen and cold desserts
instead of the pâtissier . Décorateur in larger restaurants , prepares show pieces and specialty cakes instead of the pâtissier . Boulanger ( baker ) in larger
restaurants , prepares bread , cakes , and breakfast pastries instead of the pâtissier . Boucher ( butcher ) butchers meats , poultry , and sometimes fish ; may
also be in charge of breading meat and fish items . Aboyeur ( announcer / expediter ) takes orders from the dining room and distributes them to the various
stations ; may also be performed by the sous - chef de partie . Communard prepares the meal served to the restaurant staff . Garçon de cuisine ( literally ``
kitchen boy '' ) in larger restaurants , performs preparatory and auxiliary work for support . See also ( edit ) Food portal Auguste Escoffier Chef List of
restaurant terminology Maître d'hôtel , a front of house head Notes ( edit ) Jump up ^ `` Escoffier Kitchen Brigade System Then and Now '' .
</item 3>

<item 4>
Dance
Members of the court nobility took part as performers . During the reign of Louis XIV , himself a dancer , dance became more codified . Professional dancers
began to take the place of court amateurs , and ballet masters were licensed by the French government . The first ballet dance academy was the Académie Royale
de Danse ( Royal Dance Academy ) , opened in Paris in 1661 . Shortly thereafter , the first institutionalized ballet troupe , associated with the Academy , was
formed ; this troupe began as an all - male ensemble but by 1681 opened to include women as well . 20th century concert dance brought an explosion of innovation
in dance style characterized by an exploration of freer technique . Early pioneers of what became known as modern dance include Loie Fuller , Isadora Duncan ,
Mary Wigman and Ruth St. Denis . The relationship of music to dance serves as the basis for Eurhythmics , devised by Emile Jaques - Dalcroze , which was
influential to the development of Modern dance and modern ballet through artists such as Marie Rambert .
</item 4>

<item 5>
Meritocracy
Voltaire and François Quesnay wrote favourably of the idea , with Voltaire claiming that the Chinese had `` perfected moral science '' and Quesnay advocating an
economic and political system modeled after that of the Chinese . The first European power to implement a successful meritocratic civil service was the British
Empire , in their administration of India : `` company managers hired and promoted employees based on competitive examinations in order to prevent corruption
and favoritism . '' British colonial administrators advocated the spread of the system to the rest of the commonwealth , the most `` persistent '' of which was
Thomas Taylor Meadows , Britain 's consul in Guangzhou , China . Meadows successfully argued in his Desultory Notes on the Government and People of China ,
published in 1847 , that `` the long duration of the Chinese empire is solely and altogether owing to the good government which consists in the advancement of
men of talent and merit only , '' and that the British must reform their civil service by making the institution meritocratic . This practice later was adopted
in the late nineteenth century by the British mainland , inspired by `` Chinese mandarin system . ''
</item 5>

<item 6>
Battles of Saratoga
French aid Once news of Burgoyne 's surrender reached France , King Louis XVI decided to enter into negotiations with the Americans that resulted in a formal
Franco - American alliance and French entry into the war . This moved the conflict onto a global stage . As a consequence , Britain was forced to divert
resources used to fight the war in North America to theaters in the West Indies and Europe , and rely on what turned out to be the chimera of Loyalist support
in its North American operations . Being defeated by the British in the French and Indian War more than a decade earlier , France found an opportunity of
revenge by aiding the colonists throughout the Revolutionary War . Prior to the Battle of Saratoga , France did n't fully aid the colonists . However , after
the Battles of Saratoga were conclusively won by the colonists , France realized that the Americans had the hope of winning the war , and began fully aiding the
colonists by sending soldiers , donations , loans , military arms , and supplies .
</item 6>

<item 7>
Brigade de cuisine
tempus n ° 359 ) , 2010 , 381 pages . ISBN 978 - 2 - 262 - 03318 - 7 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Brigade_de_cuisine&oldid=783032044 '' Categories : Food services occupations Restaurant terminology Culinary
terminology Hidden categories : Use dmy dates from April 2011 Talk Contents About Wikipedia Deutsch Español Français Italiano Magyar 日本 語 Shqip Edit links This
page was last edited on 30 May 2017 , at 18 : 15 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 7>

<item 8>
Philippe Petit
at 12 : 37 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 8>

<item 9>
Brigade de cuisine
6 June 2014 . Retrieved 3 May 2017 . Jump up ^ `` The Kitchen Brigade - Lucky Peach '' . 28 October 2015 . Retrieved 3 May 2017 . ^ Jump up to : Dominé , 32 . ^
Jump up to : Dominé , 33 . ^ Jump up to : The Culinary Institute of America , 8 . References ( edit ) Dominé , André ( ed . ) . Culinaria France . Cologne :
Könemann Verlagsgesellschaft mbh , 1998 . ISBN 978 - 3 - 8331 - 1129 - 7 The Culinary Institute of America ( 2006 ) . The Professional Chef ( 8th ed . ) .
Hoboken , New Jersey : John Wiley & Sons . ISBN 978 - 0 - 7645 - 5734 - 7 . Patrick Rambourg , Histoire de la cuisine et de la gastronomie françaises , Paris ,
Ed . Perrin ( coll . tempus n ° 359 ) , 2010 , 381 pages .
</item 9>

<item 10>
Drawing
The centuries have produced a canon of notable artists and draftsmen , each with their own distinct language of drawing , including : 14th , 15th and 16th :
Leonardo da Vinci Albrecht Dürer Hans Holbein the Younger Michelangelo Pisanello Raphael 17th : Claude Jacques de Gheyn II Guercino Nicolas Poussin Rembrandt
Peter Paul Rubens Pieter Saenredam 18th : François Boucher Jean - Honoré Fragonard Giovanni Battista Tiepolo Antoine Watteau 19th : Aubrey Beardsley Paul
Cézanne Jacques - Louis David Honoré Daumier Edgar Degas Théodore Géricault Francisco Goya Jean - Auguste - Dominique Ingres Pierre - Paul Prud'hon Odilon Redon
John Ruskin Georges Seurat Henri de Toulouse - Lautrec Vincent van Gogh 20th : Max Beckmann Jean Dubuffet M.C.
</item 10>

<item 11>
Bed
So much gold was used that the velvet scarcely showed . Napoleon I 's bed In the 18th century feather pillows were first used as coverings in Germany , which in
the fashions of the bed and the curious etiquette connected with the bedchamber followed France for the most part . The beds were a la duchesse , but in France
itself there was great variety both of name and shape . The custom of the `` bed of justice '' upon which the king of France reclined when he was present in
parliament , the princes being seated , the great officials standing , and the lesser officials kneeling , was held to denote the royal power even more than the
throne . Louis XI is credited with its first use and the custom lasted till the end of the monarchy . In the chambre de parade , where the ceremonial bed was
placed , certain persons , such as ambassadors or great lords , whom it was desired to honour , were received in a more intimate fashion than the crowd of
courtiers . At Versailles women received their friends in their beds , both before and after childbirth , during periods of mourning , and even directly after
marriage -- in fact in any circumstances which were thought deserving of congratulation or condolence .
</item 11>

<item 12>
List of Marvel Comics characters: B
Roekel 's men acquired the bodies . The corpses were perfect specimens : intact and filled with the lethal bio-weapon gas mixture , their flesh was still alive
. Elements of the hundred man platoon were combined with a single consciousness - the consciousness of the former platoon 's commanding officer , Rick Landau .
Brigade is capable of firing a variety of plasma bolts / ammunition from his hands and shoulders . Using this power , combined with his high rate - of - fire he
can decimate even the strongest opponents quickly and with ease . But , being a work in progress , certain mental ' irregularities ' had not been perfected .
Brigade was prone to fits of dissociative identity seizures where any number of his former teammates ' personalities broke out , rejecting the singular identity
. Besides this , Brigade is the ultimate warrior . During the imperfect invasion of New York City , Brigade encountered and fought against Wolverine . He
defeated Wolverine and later on was toppled by Iron Man during a raid on Van Roekel headquarters where all the other mutant specimens were being held in
captivity .
</item 12>

<item 13>
Brigade de cuisine
Those who work in a lesser station are commonly referred to as a demi - chef . Cuisinier ( cook ) is an independent position , usually preparing specific dishes
in a station ; may also be referred to as a cuisinier de partie . Commis ( junior cook ) also works in a specific station , but reports directly to the chef de
partie and takes care of the tools for the station . Apprenti ( e ) ( apprentice ) are often students gaining theoretical and practical training in school and
work experience in the kitchen . They perform preparatory work and / or cleaning work . Plongeur ( dishwasher or kitchen porter ) cleans dishes and utensils ,
and may be entrusted with basic preparatory jobs . Marmiton ( pot and pan washer , also known as kitchen porter ) in larger restaurants , takes care of all the
pots and pans instead of the plongeur . Rôtisseur ( roast cook ) manages a team of cooks that roasts , broils , and deep fries dishes . Grillardin ( grill cook
) in larger kitchens , prepares grilled foods instead of the rôtisseur .
</item 13>

<item 14>
History of capitalism
Free trade and globalization ( edit ) At the height of the First French Empire , Napoleon sought to introduce a `` continental system '' that would render
Europe economically autonomous , thereby emasculating British trade and commerce . It involved such stratagems as the use of beet sugar in preference to the
cane sugar that had to be imported from the tropics . Although this caused businessmen in England to agitate for peace , the government was able to persevere ,
in part because the United Kingdom was well into the industrial revolution . The war had the opposite effect -- it stimulated the growth of certain industries
like pig - iron output , which was just 68,000 tons in 1788 and soared to 244,000 tons by 1806 . 19th century Great Britain become the first global economic
superpower , because of superior manufacturing technology and improved global communications such as steamships and railroads . In 1817 , David Ricardo , James
Mill and Robert Torrens showed that free trade would benefit the industrially weak as well as the strong , in the famous theory of comparative advantage .
</item 14>

<item 15>
Brigade de cuisine
Chef de cuisine ( kitchen chef ; literally `` chief of kitchen '' ) is responsible for overall management of kitchen ; supervises staff , creates menus and new
recipes with the assistance of the restaurant manager , makes purchases of raw food items , trains apprentices , and maintains a sanitary and hygienic
environment for the preparation of food . Sous - chef de cuisine ( deputy / second kitchen chef ; literally `` subchief '' ) receives orders directly from the
chef de cuisine for the management of the kitchen , and often serves as the representative when the chef de cuisine is not present . Saucier ( saucemaker /
sauté cook ) prepares sauces and warm hors d'oeuvres , completes meat dishes , and in smaller restaurants , may work on fish dishes and prepare sautéed items .
This is one of the most respected positions in the kitchen brigade . Chef de partie ( senior chef ; literally `` chief of party '' ; party used here as a group
, in the sense of a military detail ) is responsible for managing a given station in the kitchen , specializing in preparing particular dishes there . Those who
work in a lesser station are commonly referred to as a demi - chef .
</item 15>

<item 16>
Brigade de cuisine
Brigade de cuisine - wikipedia Brigade de cuisine Jump to : navigation , search Brigade de cuisine ( French : ( bʁiɡad də kɥizin ) , kitchen brigade ) is a
system of hierarchy found in restaurants and hotels employing extensive staff , commonly referred to as `` kitchen staff '' in English - speaking countries .
The concept was developed by Georges Auguste Escoffier . This structured team system delegates responsibilities to different individuals who specialize in
certain tasks in the kitchen . Contents ( hide ) 1 List of positions 2 See also 3 Notes 4 References List of positions ( edit ) This is an exhaustive list of
the different members of the kitchen brigade system . Only the largest of establishments would have an extensive staff of this size . As noted under some titles
, certain positions are combined into other positions when such a large staff is unnecessary . Note : Despite the use of chef in English as the title for a cook
, the word actually means `` chief '' or `` head '' in French . Similarly , cuisine means `` kitchen '' , but also refers to food or cooking generally , or a
type of food or cooking .
</item 16>

<item 17>
Thanksgiving dinner
New York : Lantern Books . p. 53 . ISBN 978 - 1 - 930051 - 88 - 1 . Jump up ^ Smith , Kathy M. ( 2001 ) . Gold Medal CCC Company 1538 : A Documentary . Paducah
, KY : Turner Pub. Co. p. 98 . ISBN 978 - 1 - 56311 - 642 - 1 . Jump up ^ `` The Project Gutenberg eBook of The White House Cookbook , by Mrs. F.L. Gillette &
Hugo Ziemann '' . Gutenberg.org. 2004 - 11 - 02 . Retrieved 2014 - 02 - 13 . Jump up ^ FOOD : Decontrolled . Time ( June 23 , 1947 ) . Retrieved March 27 , 2018
. Jump up ^ Humes , Michele ( November 23 , 2009 ) . `` The Way We Ate : The Year Harry Truman Passed on Pumpkin Pie '' . Diner 's Journal . The New York Times
. Retrieved November 17 , 2017 .
</item 17>

<item 18>
History of capitalism
The authors noted most for establishing the English mercantilist system include Gerard de Malynes and Thomas Mun , who first articulated the Elizabethan System
. The latter 's England 's Treasure by Forraign Trade , or the Balance of our Forraign Trade is The Rule of Our Treasure gave a systematic and coherent
explanation of the concept of balance of trade . It was written in the 1620s and published in 1664 . Mercantile doctrines were further developed by Josiah Child
. Numerous French authors helped to cement French policy around mercantilism in the 17th century . French mercantilism was best articulated by Jean - Baptiste
Colbert ( in office , 1665 -- 1683 ) , although his policies were greatly liberalised under Napoleon . Doctrines ( edit ) Under mercantilism , European
merchants , backed by state controls , subsidies , and monopolies , made most of their profits from the buying and selling of goods .
</item 18>

<item 19>
Brigade de cuisine
Friturier ( fry cook ) in larger kitchens , prepares fried foods instead of the rôtisseur . Poissonnier ( fish cook ) prepares fish and seafood dishes .
Entremetier ( entrée preparer ) prepares soups and other dishes not involving meat or fish , including vegetable dishes and egg dishes . Potager ( soup cook )
in larger kitchens , reports to the entremetier and prepares the soups . Legumier ( vegetable cook ) in larger kitchens , also reports to the entremetier and
prepares the vegetable dishes . Garde manger ( pantry supervisor ; literally `` food keeper '' ) is responsible for preparation of cold hors d'oeuvres , pâtés ,
terrines and aspics ; prepares salads ; organizes large buffet displays ; and prepares charcuterie items . Tournant ( spare hand / roundsman ) moves throughout
the kitchen , assisting other positions in kitchen . Pâtissier ( pastry cook ) prepares desserts and other meal - end sweets , and for locations without a
boulanger , also prepares breads and other baked items ; may also prepare pasta for the restaurant .
</item 19>

<item 20>
Philippe Petit
Petit and his crew gained entry into the towers several times and hid in upper floors and on the roofs of the unfinished buildings in order to study security
measures , in addition to analyzing the construction and identifying places to anchor the wire and cavalletti . Using his own observations , drawings , and
Moore 's photographs , Petit constructed a scale model of the towers in order to design the needed rigging to prepare for the wire walk . Working from an ID of
an American who worked in the building , Petit made fake identification cards for himself and his collaborators ( claiming that they were contractors who were
installing an electrified fence on the roof ) to gain access to the buildings . Prior to this , Petit had carefully observed the clothes worn by construction
workers and the kinds of tools they carried . He also took note of the clothing of office workers so that some of his collaborators could pose as white collar
workers . He observed what time the workers arrived and left , so he could determine when he would have roof access . As the target date of his `` coup ''
approached , he claimed to be a journalist with Metropolis , a French architecture magazine , so that he could gain permission to interview the workers on the
roof .
</item 20>
=== END ITEM id=1b76425964d7e60d ===

=== ITEM id=1944852bebf3bfe6 ===
Gold sentences and facts:
Sentence 0: The season is scheduled to be released on March 8 , 2018 .
  Fact 0.0: The season is scheduled to be released on March 8, 2018.

Retrieved items:
<item 1>
Jessica Jones (season 2)
`` ' Jessica Jones ' : Raelle Tucker Joins Netflix Series As Executive Producer '' . Deadline.com . Archived from the original on April 1 , 2016 . Retrieved
March 31 , 2016 . ^ Jump up to : Dibdin , Emma ( September 20 , 2016 ) . `` What To Expect From the Second Season of Jessica Jones '' . Esquire . Archived from
the original on September 20 , 2016 . Retrieved September 20 , 2016 . ^ Jump up to : Ryan , Maureen ( October 22 , 2016 ) . `` ' Jessica Jones ' Hires All Women
Directors for Season 2 , Showrunner Says '' . Variety . Archived from the original on October 23 , 2016 . Retrieved October 23 , 2016 . ^ Jump up to : Schwartz
, Terri ( August 9 , 2016 ) . `` Jessica Jones Showrunner Melissa Rosenberg Previews The Defenders Aftermath And Season 2 Plans '' . IGN . Archived from the
original on August 10 , 2016 .
</item 1>

<item 2>
Jessica Jones (season 2)
IGN . Archived from the original on August 10 , 2016 . Retrieved August 9 , 2016 . ^ Jump up to : Ge , Linda ( January 17 , 2016 ) . `` ' Jessica Jones '
Showrunner on Season 2 : ' Her Damage Goes Beyond Killgrave ' '' . TheWrap . Archived from the original on January 18 , 2016 . Retrieved January 18 , 2016 . ^
Jump up to : Atkinson , S. ( August 18 , 2017 ) . `` ' Jessica Jones ' Season 2 Clues From Krysten Ritter Should Get Fans Jonsin ' For New Episodes '' . Bustle
. Archived from the original on August 21 , 2017 . Retrieved August 21 , 2017 . ^ Jump up to : Li , Shirley ( December 8 , 2017 ) . `` Marvel 's Jessica Jones :
David Tennant 's Kilgrave returns to torment Jessica in season 2 first look '' . Entertainment Weekly .
</item 2>

<item 3>
Jessica Jones (season 2)
On Jones becoming famous after her heroics in the first season , Ritter said , `` She keeps her circle small because she does n't want people in her life , so
there 's no textbook on how to deal with new popularity or new eyes on you . '' Speaking on the social issues she hoped to tackle in the season , after covering
`` issues of choice , interracial relationships , domestic violence , ( and ) issues of consent '' while also exploring `` feminism and being a woman in this
world '' in the first , Rosenberg said , `` I 'm not quite sure yet what the social issues are that we 're dealing with ( in season 2 ) . We 're just trying to
find some resonance for ( Jessica Jones ) and a new place to push her , to give Krysten something new to play and really push the boundaries of the character .
'' After much of the first season was taken from the Alias comic book , Rosenberg wanted to continue that trend with the second season , but acknowledged that
`` the MCU is very different from the comics in terms of its mythology . In the books there were things building towards Civil War and all that , and here that
's not the case .
</item 3>

<item 4>
Jessica Jones (season 2)
They are joined by Leah Gibson and J.R. Ramirez . The second season was ordered in January 2016 , with filming beginning in April 2017 , back - to - back with
the miniseries Marvel 's The Defenders . Filming concluded in September 2017 . The season is scheduled to be released on March 8 , 2018 . Contents ( hide ) 1
Cast 1.1 Main 1.2 Notable guests 2 Production 2.1 Development 2.2 Writing 2.3 Casting 2.4 Filming 3 Release 3.1 Marketing 4 References 5 External links Cast (
edit ) Further information : List of Jessica Jones characters Main ( edit ) Krysten Ritter as Jessica Jones Rachael Taylor as Patricia `` Trish '' Walker Carrie
- Anne Moss as Jeri Hogarth Eka Darville as Malcolm Ducasse Leah Gibson as Ingrid J.R.
</item 4>

<item 5>
The 13-episode second season of Netflix’s *Jessica Jones*, set in the MCU, follows Jessica as she pursues a new case and confronts the lasting effects of her
trauma and killing Kilgrave. Krysten Ritter returns alongside Rachael Taylor, Carrie-Anne Moss and Eka Darville; newcomers include Leah Gibson and J.R. Ramirez,
while David Tennant reprises Kilgrave. Melissa Rosenberg remains showrunner. Filmed in New York from April to September 2017
</item 5>

<item 6>
Jessica Jones (season 2)
Jump up ^ Arrant , Christ ( April 6 , 2017 ) . `` Maleficent Actor Cast As ' Undisclosed Character ' For Jessica Jones ' 2nd Season '' . Newsarama . Archived
from the original on April 8 , 2017 . Retrieved April 8 , 2017 . Jump up ^ Hood , Cooper ( March 19 , 2017 ) . `` The Defenders Has Finished Filming '' . Screen
Rant . Archived from the original on March 20 , 2017 . Retrieved March 19 , 2017 . Jump up ^ Russell , Scarlett ( May 11 , 2016 ) . `` Defenders and Jessica
Jones season 2 will be filmed back to back , says Krysten Ritter '' . Digital Spy . Archived from the original on May 12 , 2016 . Retrieved May 12 , 2016 . Jump
up ^ Zegers , Kelly ( June 6 , 2017 ) . `` Netflix hit ' Jessica Jones ' films at Long Island Aquarium '' . Northforker .
</item 6>

<item 7>
Jessica Jones (season 2)
Deadline.com . Archived from the original on November 19 , 2015 . Retrieved November 18 , 2015 . ^ Jump up to : Ritter , Stephanie ( May 12 , 2016 ) . Jessica
Jones Season Two Details Revealed ! ( Exclusive ! ) . Nerdist Industries . Retrieved May 14 , 2016 . Jump up ^ Schwartz , Terri ( January 17 , 2016 ) . `` How
Jessica Jones ' Final Triumph Is n't An Easy Resolution '' . IGN . Archived from the original on January 19 , 2016 . Retrieved January 19 , 2016 . Jump up ^
Goldman , Eric ( January 17 , 2016 ) . `` Jessica Jones : Rachael Taylor on Trish 's Potential Hellcat Future in Season 2 '' . IGN . Archived from the original
on January 18 , 2016 . Retrieved January 18 , 2016 . Jump up ^ Radish , Christina ( January 28 , 2016 ) .
</item 7>

<item 8>
Jessica Jones (season 2)
Retrieved September 7 , 2016 . External links ( edit ) Marvel 's Jessica Jones on IMDb Marvel 's Jessica Jones at TV.com Jessica Jones Brian Michael Bendis
Michael Gaydos Supporting characters Luke Cage Carol Danvers Jessica Drew Ben Urich Enemies Man Mountain Marko Purple Man Publications Alias The Pulse Jessica
Jones In other media Jessica Jones season 1 characters Related articles Daily Bugle New Avengers Marvel Cinematic Universe Feature films Phase One Iron Man The
Incredible Hulk Iron Man 2 Thor Captain America : The First Avenger The Avengers accolades Phase Two Iron Man 3 Thor : The Dark World Captain America : The
Winter Soldier Guardians of the Galaxy Avengers : Age of Ultron Ant - Man Phase Three Captain America : Civil War Doctor Strange Guardians of the Galaxy Vol. 2
Spider - Man : Homecoming Thor : Ragnarok Black Panther Avengers : Infinity War production Ant - Man and the Wasp Untitled Avengers film production Television
series ABC Agents of S.H.I.E.L.D.
</item 8>

<item 9>
Jessica Jones (season 2)
This was a goal that `` Marvel was completely on board with '' , and given the demand of many talented female directors at the time , the series ' producers
looked to book only female directors first , and approach male directors later in the pre-production phase if needed . Another member of the production
suggested that the series book only female directors for the season , which Rosenberg `` had n't contemplated ( as a ) concept prior to that conversation '' .
She quickly made that the goal of the production , and in October 2016 , Rosenberg confirmed that all 13 episodes of the season would be directed by women .
Release ( edit ) The second season of Jessica Jones is scheduled to be released on March 8 , 2018 , on the streaming service Netflix worldwide , in Ultra HD 4K
and high dynamic range . Marketing ( edit ) In December 2017 , a teaser trailer for the season was released , along with announcing the season release date .
References ( edit ) ^ Jump up to : Arrant , Chris ( January 17 , 2016 ) . `` JESSICA JONES Renewed For Second Season '' . Newsarama .
</item 9>

<item 10>
Jessica Jones (season 2)
Jump up ^ Ryan , Maureen ( November 20 , 2015 ) . `` ' Jessica Jones ' Showrunner Melissa Rosenberg Talks About Her Tough Heroine '' . Variety . Archived from
the original on November 21 , 2015 . Retrieved November 21 , 2015 . Jump up ^ Fitzpatrick , Kevin ( July 27 , 2016 ) . `` New ' Jessica Jones , ' ' Daredevil '
and ' Punisher ' No Earlier Than 2018 ? '' . ScreenCrush . Archived from the original on July 29 , 2016 . Retrieved July 28 , 2016 . Jump up ^ Friedlander ,
Whitney ( January 17 , 2016 ) . `` ' Jessica Jones ' Renewed for Season 2 on Netflix '' . Variety . Archived from the original on January 17 , 2016 . Retrieved
January 18 , 2016 . Jump up ^ Andreeva , Nellie ( March 31 , 2016 ) . `` ' Jessica Jones ' : Raelle Tucker Joins Netflix Series As Executive Producer '' .
</item 10>

<item 11>
Jessica Jones (season 2)
People do n't just heal '' . She added that Jones ' killing of Kilgrave at the end of the first season was `` a life changing experience '' and something that
would affect the character going forward . Rosenberg also stated that the season would be `` about digging deeper into this chaos and peeling back those layers
( of Jones ' life ) , just going to the core of her being '' after the first season focused on Jones ' trauma and facing her abuser . Casting ( edit ) After the
season was ordered , several main cast members revealed that they would return for the second season , including Ritter as Jessica Jones , Rachael Taylor as
Patricia `` Trish '' Walker , and Carrie - Anne Moss as Jeri Hogarth . Eka Darville also reprises his role as Malcolm Ducasse . In March 2017 , J.R. Ramirez was
cast as Oscar , which was revealed in July after the airing of his character 's death on Power . By that month , Leah Gibson had also joined the cast , in the
role of Ingrid .
</item 11>

<item 12>
Jessica Jones (season 2)
On January 17 , 2016 , Netflix ordered a second season of 13 episodes . Raelle Tucker joined the season as an executive producer and writer , replacing Liz
Friedman from the first season , who departed the series to work on the pilot for the ABC series , Conviction . Writing ( edit ) Rosenberg and the season 's
writers were halfway through the writing process by August 2016 , with the scripts completed by the end of October 2016 . With The Defenders releasing before
the season , Rosenberg used the miniseries as an opportunity to help `` set up '' elements for the season , working with The Defenders executive producers and
writers Doug Petrie and Marco Ramirez to do so . Rosenberg wanted to `` continue with ( the Jessica Jones ) character '' in the season , saying , `` She 's a
very damaged character , her damage goes beyond ( David Tennant 's ) Kilgrave . There 's a lot to mine from in her backstory and in her present day situation ''
.
</item 12>

<item 13>
Jessica Jones (season 2)
Retrieved August 14 , 2017 . Jump up ^ Schwartz , Terri ( January 7 , 2015 ) . `` Netflix announces ' Daredevil , ' ' Bloodline , ' ' Kimmy Schmidt ' premiere
dates '' . Zap2It . Archived from the original on January 10 , 2015 . Retrieved January 10 , 2015 . Jump up ^ Goldman , Eric ( July 28 , 2015 ) . `` Netflix On
Marvel Series Release Plan And If Punisher Could Get A Spinoff '' . IGN . Archived from the original on July 28 , 2015 . Retrieved July 28 , 2015 . Jump up ^
Weintraub , Steve ( October 12 , 2015 ) . `` Krysten Ritter & Showrunner Melissa Rosenberg Talk ' Jessica Jones ' at NYCC '' . Collider . Archived from the
original on October 14 , 2015 . Retrieved October 15 , 2015 . Jump up ^ Ryan , Maureen ( November 20 , 2015 ) .
</item 13>

<item 14>
Jessica Jones (season 2)
There 's a lot to mine from in her backstory and in her present day situation '' . Actress Krysten Ritter said that the second season would evolve from the
first , and that for Jones , `` The first season was in her head and the second season is in her heart , '' adding that Jones `` is in a pretty dark headspace
'' at the beginning of the season and that the season would be `` more of an emotional thriller this time . '' On whether Tennant could return for the second
season , Rosenberg said , `` Sure , when you have David Tennant , you want him around forever ... But the show is called Jessica Jones and the story is about
Jessica 's arc and how does that play out in its best form ? '' It was noted that Kilgrave would be `` hard to top '' though , with Marvel Television head Jeph
Loeb saying , `` One of the things that 's important about any Marvel show is your hero is often defined by how strong your antagonist is , '' with Rosenberg
adding that the objective for the new villain , or villains , for the season would be not to match or do what was done with Kilgrave .
</item 14>

<item 15>
Jessica Jones (season 2)
`` JESSICA JONES Renewed For Second Season '' . Newsarama . Archived from the original on January 18 , 2016 . Retrieved January 18 , 2016 . ^ Jump up to : Beard
, Jim ( February 3 , 2016 ) . `` Rachael Taylor Deals with Trish Walker 's Inner Demons in ' Marvel 's Jessica Jones ' '' . Marvel.com . Archived from the
original on February 5 , 2016 . Retrieved February 5 , 2016 . ^ Jump up to : Beard , Jim ( February 5 , 2016 ) . `` Carrie - Anne Moss Pays for Hogarth 's Sins
in ' Marvel 's Jessica Jones ' '' . Marvel.com . Archived from the original on February 6 , 2016 . Retrieved February 6 , 2016 . ^ Jump up to : Perry , Spencer
( August 17 , 2017 ) . `` Jessica Jones Season 2 Set Photos Tease How Kilgrave Returns '' . ComingSoon.net .
</item 15>

<item 16>
Jessica Jones (season 2)
`` Netflix hit ' Jessica Jones ' films at Long Island Aquarium '' . Northforker . Archived from the original on June 12 , 2017 . Retrieved June 12 , 2017 . Jump
up ^ Ridgely , Charlie ( September 15 , 2017 ) . `` Filming Wraps on ' Jessica Jones ' Season 2 '' . Comicbook.com . Archived from the original on September 15
, 2017 . Retrieved September 15 , 2017 . ^ Jump up to : Ramos , Dino - Ray ( December 9 , 2017 ) . `` ' Marvel 's Jessica Jones ' : Season 2 Premiere Date Set
For Netflix Superhero Series '' . Deadline.com . Archived from the original on December 10 , 2017 . Retrieved December 10 , 2017 . Jump up ^ `` Marvel 's
Jessica Jones '' . Netflix . Archived from the original on September 7 , 2016 . Retrieved September 7 , 2016 .
</item 16>

<item 17>
Jessica Jones (season 2)
Ramirez as Oscar Notable guests ( edit ) David Tennant as Kilgrave Production ( edit ) Development ( edit ) In January 2015 , Netflix COO Ted Sarandos stated
that Jessica Jones the series was `` eligible to go into multiple seasons for sure '' and Netflix would look at `` how well ( they ) are addressing both the
Marvel fanbase but also the broader fanbase '' in terms of determining if additional seasons would be appropriate . In July 2015 , Sarandos said some of the
Defender series would `` selectively have multiple seasons as they come out of the gate , '' with series showrunner Melissa Rosenberg saying she was hopeful
Jessica Jones would get an additional season before Marvel 's The Defenders . Rosenberg later expanded on this , saying that Marvel Television and Netflix were
working out the placement of a potential second season , though `` ( i ) t might not be possible from a logistical standpoint '' to have a second season of
Jessica Jones debut before The Defenders ; Sarandos later confirmed this to be the case , stating that the season would air after The Defenders released in 2017
.
</item 17>

<item 18>
Jessica Jones (season 2)
Jessica Jones ( season 2 ) - wikipedia Jessica Jones ( season 2 ) Jump to : navigation , search Jessica Jones ( season 2 ) Promotional poster Starring Krysten
Ritter Rachael Taylor Carrie - Anne Moss Eka Darville Leah Gibson J.R. Ramirez Country of origin United States Release Original network Netflix Season
chronology ← Previous Season 1 List of Jessica Jones episodes The second season of the American web television series Jessica Jones , which is based on the
Marvel Comics character of the same name , follows Jones as she takes on a new case after the events surrounding her encounter with Kilgrave . It is set in the
Marvel Cinematic Universe ( MCU ) , sharing continuity with the films and other television series of the franchise . The season will be produced by Marvel
Television in association with ABC Studios and Tall Girls Productions , with Melissa Rosenberg serving as showrunner . Krysten Ritter stars as Jones , with
Rachael Taylor , Carrie - Anne Moss , and Eka Darville also returning from the first season . They are joined by Leah Gibson and J.R. Ramirez .
</item 18>

<item 19>
Jessica Jones (season 2)
Entertainment Weekly . Archived from the original on December 28 , 2017 . Retrieved December 28 , 2017 . Jump up ^ Bentley , Jean ( January 18 , 2016 ) . `` Do
Jessica Jones and Luke Cage Have a Future ? Krysten Ritter Hopes So '' . E !. Archived from the original on January 18 , 2016 . Retrieved January 18 , 2016 . ^
Jump up to : Abrams , Natalie ( August 12 , 2016 ) . `` Jessica Jones boss teases Jessica - Trish dynamic in season 2 '' . Entertainment Weekly . Archived from
the original on August 13 , 2016 . Retrieved August 13 , 2016 . Jump up ^ Patten , Dominic ( November 18 , 2015 ) . `` ' Marvel 's Jessica Jones ' EP Melissa
Rosenberg On Luke Cage , Season 2 , ' Supergirl ' & Gender Parity In Hollywood '' . Deadline.com . Archived from the original on November 19 , 2015 .
</item 19>

<item 20>
Jessica Jones (season 2)
Jump up ^ Radish , Christina ( January 28 , 2016 ) . `` ' Jessica Jones ' Cast on Season 2 Possibilities , Sex Scenes , and ' Luke Cage ' '' . Collider.com .
Archived from the original on January 29 , 2016 . Retrieved January 29 , 2016 . Jump up ^ Roots , Kimberley ( July 31 , 2017 ) . `` Power 's J.R. Ramirez Breaks
Down Julio 's Ultimate Mistake , Plus : What Marvel Show Is He Headed To ? '' . TVLine . Archived from the original on August 1 , 2017 . Retrieved August 1 ,
2017 . Jump up ^ Hibberd , Jame ( April 6 , 2017 ) . `` Jessica Jones casts Oscar nominee in major season 2 mystery role '' . Entertainment Weekly . Archived
from the original on April 6 , 2017 . Retrieved April 6 , 2017 . Jump up ^ Arrant , Christ ( April 6 , 2017 ) .
</item 20>
=== END ITEM id=1944852bebf3bfe6 ===

=== ITEM id=a4226f6957b2f0f9 ===
Gold sentences and facts:
Sentence 0: In 1991 , the brainwashed super-soldier James `` Bucky '' Barnes is dispatched from a Hydra base in Siberia to intercept an automobile carrying a case of super-soldier serum . In the present day , approximately one year after Ultron 's defeat in the nation of Sokovia at the hands of the Avengers , Steve Rogers , Natasha Romanoff , Sam Wilson , and Wanda Maximoff stop Brock Rumlow from stealing a biological weapon from a lab in Lagos . Rumlow blows himself up , hoping to kill Rogers . When Maximoff throws the explosion into the sky with telekinesis , it damages a nearby building , killing several Wakandan humanitarian workers .
  Fact 0.0: In 1991, the brainwashed super-soldier James 'Bucky' Barnes was dispatched from a Hydra base in Siberia.
  Fact 0.1: In 1991, James 'Bucky' Barnes was dispatched to intercept an automobile carrying a case of super-soldier serum.
  Fact 0.2: In the present day, Ultron's defeat in the nation of Sokovia at the hands of the Avengers happened approximately one year earlier.
  Fact 0.3: Ultron was defeated in the nation of Sokovia by the Avengers.
  Fact 0.4: In the present day, Steve Rogers, Natasha Romanoff, Sam Wilson, and Wanda Maximoff stop Brock Rumlow from stealing a biological weapon from a lab in Lagos.
  Fact 0.5: Brock Rumlow blows himself up.
  Fact 0.6: Brock Rumlow hoped to kill Steve Rogers by blowing himself up.
  Fact 0.7: Wanda Maximoff throws the explosion into the sky with telekinesis.
  Fact 0.8: The explosion damages a nearby building.
  Fact 0.9: The explosion killed several Wakandan humanitarian workers.

Retrieved items:
<item 1>
Captain America: Civil War
Satisfied that he got Stark and Rogers to fight each other , Zemo attempts suicide , but T'Challa stops him and takes him to the authorities . In the aftermath
, Stark provides Rhodes with exoskeletal leg braces that allow him to walk again , while Rogers breaks his allies out of the Raft . In a mid-credits scene ,
Barnes , granted asylum in Wakanda , chooses to return to cryogenic sleep until a cure for his brainwashing is found . In a post-credits scene , Parker tests a
new gadget built by Stark . Cast ( edit ) ( L-R ) Nate Moore , Kevin Feige , the Russo brothers , Paul Bettany , Daniel Brühl , Robert Downey , Jr. , Chris
Evans , Tom Holland , Paul Rudd , Elizabeth Olsen , Jeremy Renner , Anthony Mackie , Sebastian Stan , and Emily VanCamp at the London premiere Chris Evans as
Steve Rogers / Captain America : The leader of a faction of Avengers against regulation ; a World War II veteran who was enhanced to the peak of human
physicality and frozen in suspended animation , before waking up in the modern world .
</item 1>

<item 2>
Captain America: Civil War
The film 's Southeast Asia premiere was held on April 21 at the Marina Bay Sands resort in Singapore , while the European premiere took place at Vue Cinemas in
Westfield London on April 26 . The film was released internationally starting from April 27 , releasing in 61 countries its first weekend , including the United
Kingdom on April 29 . The North America release on May 6 , took place in over 4,200 theaters , of which 3,300 were in 3D , along with 378 IMAX theaters , 480
premium large - format , and 161 D - Box locations . Internationally , the film opened in 955 IMAX theaters , while South Korea saw Civil War open in an ``
unprecedented '' 1,989 theaters . In September 2014 , TNT acquired the cable broadcast rights for Captain America : Civil War to air two years after its
theatrical release . Marketing ( edit ) In early July 2015 , Marvel began a viral marketing campaign for Ant - Man featuring Leslie Bibb , reprising her role
from the Iron Man films as journalist Christine Everhart , reporting for the faux news program , WHIH Newsfront .
</item 2>

<item 3>
*Captain America: Civil War* (2016) begins with brainwashed Bucky Barnes intercepting a car carrying super-soldier serum for Hydra in 1991. About a year after
the Avengers’ victory over Ultron in Sokovia, Steve Rogers, Natasha Romanoff, Sam Wilson, and Wanda Maximoff stop Brock Rumlow from stealing a biological weapon
in Lagos. Rumlow detonates an explosion, hoping to kill Rogers.
</item 3>

<item 4>
Captain America: Civil War
In August 2014 , the Russos stated that the film would be set `` a couple years '' after The Winter Soldier , and would continue to focus on Steve Rogers '
relationship with Bucky Barnes as well as the political themes related to Captain America . Anthony stated , `` The character was invented for an explicitly
political purpose . So it 's hard to get away from that nature . '' The Russos also said that they would be `` bringing some new elements to the table that will
give us a twist on Winter Soldier '' , and indicated that filming was scheduled to begin in Atlanta . They described themselves as `` ecstatic '' with a first
draft of the screenplay submitted by Markus and McFeely , and also stated that the film 's title would be announced `` in a month or so at most '' , and that
the concept and title for the film came from Feige , who had it `` for a while '' . In September , Joe expanded by saying the film would have another `` big
idea that alters the universe as a whole in some way '' similar to S.H.I.E.L.D. falling in The Winter Soldier .
</item 4>

<item 5>
*Captain America: Civil War* (2016), directed by Anthony and Joe Russo and written by Christopher Markus and Stephen McFeely, is the MCU’s 13th film and
concludes the Captain America trilogy. Inspired partly by the 2006 comic storyline, it pits Steve Rogers against Tony Stark over international oversight of the
Avengers. Zemo engineers their conflict; T’Challa captures him. Stark helps Rhodes walk again, Rogers frees his allies, and Barnes returns to cryogenic sleep in
Wak
</item 5>

<item 6>
*Captain America: Civil War* is a 2016 American superhero film from Marvel Studios, directed by Anthony and Joe Russo and distributed by Walt Disney Studios.
Starring Chris Evans, Robert Downey Jr., Scarlett Johansson, Sebastian Stan, and Chadwick Boseman, it is based on Marvel’s Captain America character. The film
premiered April 12 and opened in the U.S. May 6, 2016. It runs 147 minutes, had a reported $250 million budget,
</item 6>

<item 7>
Captain America: Civil War
Contents ( hide ) 1 Plot 2 Cast 3 Production 3.1 Development 3.2 Pre-production 3.3 Filming 3.4 Post-production 3.4. 1 Visual effects 4 Music 5 Release 5.1
Marketing 5.1. 1 Merchandise 5.2 Home media 6 Reception 6.1 Box office 6.1. 1 United States and Canada 6.1. 2 Other territories 6.2 Critical response 6.3
Accolades 7 Future 8 Notes 9 References 10 External links Plot ( edit ) In 1991 , the brainwashed super-soldier James `` Bucky '' Barnes is dispatched from a
Hydra base in Siberia to intercept an automobile carrying a case of super-soldier serum . In the present day , approximately one year after Ultron 's defeat in
the nation of Sokovia at the hands of the Avengers , Steve Rogers , Natasha Romanoff , Sam Wilson , and Wanda Maximoff stop Brock Rumlow from stealing a
biological weapon from a lab in Lagos . Rumlow blows himself up , hoping to kill Rogers .
</item 7>

<item 8>
Captain America: Civil War
In one program , Everhart discusses events leading to Captain America : Civil War . The post-credits scene for Ant - Man featured footage shot by the Russo
brothers for Captain America : Civil War , showing Wilson and Rogers with Barnes in their custody , and unable to contact Stark because of `` the accords '' ;
Wilson mentions that he `` know ( s ) a guy '' , implying Lang . Feige explained that when the post-credit sequence appears in Civil War it may appear with ``
different takes ... different angles . '' Stan said the scene was shot in early May 2015 , and would appear in the middle of Civil War . The first footage of
the film debuted in August 2015 at the D23 Expo . Additional footage was shown in September 2015 at the Asia Pop Comic Convention . The footage shown at the D23
Expo and 2015 Asia Pop Comic Convention received an overwhelmingly positive response from the audiences . The first trailer for the film debuted on Jimmy Kimmel
Live ! on November 25 , 2015 , and within hours became the number one trending topic on Twitter .
</item 8>

<item 9>
Marvel set *Captain America: Civil War* for May 6, 2016, with cinematographer Trent Opaloch returning and filming expected to begin in April 2015. Writers
Christopher Markus and Stephen McFeely aimed to blend the tones of *The First Avenger* and *The Winter Soldier*. The Russo brothers described a
psychological-thriller influence, citing *Seven*, *Fargo*, *The Godfather*, westerns, and Brian De Palma, while promising more humor
</item 9>

<item 10>
Captain America: Civil War
wikipedia.org/w/index.php?title=Captain_America:_Civil_War&oldid=819487324 '' Categories : 2016 films English - language films 2010s action thriller films 2010s
adventure films 2010s psychological thriller films 2010s science fiction films 2010s superhero films 2016 3D films American 3D films American action thriller
films American films American political thriller films American psychological thriller films American science fiction action films American science fiction
thriller films American sequel films Babelsberg Studio films Captain America films Crossover films Drone films Films scored by Henry Jackman Films about revenge
Films about terrorism Films based on works by Mark Millar Films directed by Anthony and Joe Russo Films set in 1991 Films set in Berlin Films set in Bucharest
Films set in Cleveland Films set in Germany Films set in Lagos Films set in London Films set in Massachusetts Films set in New York ( state ) Films set in
Queens , New York Films set in Siberia Films set in Vienna Films set in prison Films set in a fictional African country Films shot at Pinewood Atlanta Studios
Films shot in Atlanta Films shot in Berlin Films shot in Brazil Films shot in Germany Films shot in Norway Films shot
</item 10>

<item 11>
Captain America: Civil War
We wanted to figure out very personal reasons why everyone 's relationship to this idea of registration is going to become complicated . That 's what the
relationship between Steve and Bucky allowed us to do , to get very personal in terms of why people would lean one way or the other . '' Executive producer Nate
Moore added that `` it felt like it was kind of the right time '' to adapt `` Civil War '' given The Avengers , plus many of the Phase Two films ( Thor : The
Dark World , The Winter Soldier , and Avengers : Age of Ultron ) , all dealt with `` world - ending experiences . We felt like we had to tell the next step in
that story , which is ... what is the world 's reaction ? '' In November 2014 , Daniel Brühl joined the cast in an unspecified role , while Anthony Mackie and
Frank Grillo were confirmed to return as Sam Wilson / Falcon and Brock Rumlow / Crossbones , respectively .
</item 11>

<item 12>
Captain America: Civil War
Following the November 2014 hacking of Sony Pictures ' computers , emails between Sony Pictures Entertainment co-chairman Amy Pascal and president Doug Belgrad
were released stating that Marvel wanted to include Spider - Man ( whose film rights are licensed to Sony ) in the film , but talks between the studios
concerning this were believed to have broken down . However , in February 2015 , Sony Pictures and Marvel Studios reached a licensing deal for the use of Spider
- Man in an MCU film , and reports indicated that the character would indeed appear in Civil War . The Russos stated they were lobbying for months to include
the character in the film . In January 2015 , Mackie revealed that , in addition to Atlanta , filming locations would include Puerto Rico and Berlin , while the
Russo brothers confirmed that Scarlett Johansson would return in the film as Natasha Romanoff / Black Widow . Editor Jeffrey Ford , who worked on The Winter
Soldier , also signed on for Civil War . In March 2015 , Jeremy Renner was revealed to be reprising his role as Clint Barton / Hawkeye .
</item 12>

<item 13>
Captain America: Civil War
Captain America : Civil War - Wikipedia Captain America : Civil War Jump to : navigation , search Captain America : Civil War Theatrical release poster Directed
by Anthony Russo Joe Russo Produced by Kevin Feige Screenplay by Christopher Markus Stephen McFeely Based on Captain America by Joe Simon Jack Kirby Starring
Chris Evans Robert Downey Jr . Scarlett Johansson Sebastian Stan Anthony Mackie Don Cheadle Jeremy Renner Chadwick Boseman Paul Bettany Elizabeth Olsen Paul
Rudd Emily VanCamp Tom Holland Frank Grillo William Hurt Daniel Brühl Music by Henry Jackman Cinematography Trent Opaloch Edited by Jeffrey Ford Matthew Schmidt
Production company Marvel Studios Distributed by Walt Disney Studios Motion Pictures Release date April 12 , 2016 ( 2016 - 04 - 12 ) ( Dolby Theatre ) May 6 ,
2016 ( 2016 - 05 - 06 ) ( United States ) Running time 147 minutes Country United States Language English Budget $250 million Box office $1.153 billion Captain
America : Civil War is a 2016 American superhero film based on the Marvel Comics character Captain America , produced by Marvel Studios and distributed by Walt
Disney Studios Motion Pictures .
</item 13>

<item 14>
Captain America: Civil War
Following positive reactions to test screenings of The Winter Soldier , the Russo brothers were brought back to direct in early 2014 . The film 's title and
premise were revealed in October 2014 , along with Downey 's casting ; additional cast members joined in the following months . Principal photography began in
April 2015 at Pinewood Atlanta Studios in Fayette County , Georgia , and continued in the Metro Atlanta area before concluding in Germany in August 2015 , with
the film being the first to use IMAX 's digital 2D cameras ( for the film 's central airport fight sequence ) . Visual effects were provided by nearly 20
different studios during the post-production process . Captain America : Civil War held its world premiere in Los Angeles on April 12 , 2016 , and was released
in the United States on May 6 , 2016 , in 3D and IMAX 3D . The film became a critical and commercial success , grossing over $1.1 billion worldwide , making it
the highest - grossing film of 2016 and , at the time , the 12th - highest - grossing film ever .
</item 14>

<item 15>
*Captain America: Civil War* pits Steve Rogers against Tony Stark over government oversight of the Avengers, after a bombing and Zemo’s manipulation expose
Barnes’s past. The conflict fractures the team and culminates in a personal fight over Stark’s parents; T’Challa captures Zemo, while Rogers frees his allies
and Barnes finds refuge in Wakanda. The film introduces Black Panther and Spider-Man, features Ant-Man’s Giant-Man debut, and emphasizes betrayal,
accountability, and character-driven emotion over
</item 15>

<item 16>
*Captain America: Civil War* (2016), directed by Anthony and Joe Russo, is the MCU’s 13th film and concludes the Captain America trilogy. After a mission causes
civilian deaths, international Accords divide Steve Rogers and Tony Stark; Zemo exploits their conflict, while Spider-Man and Black Panther debut. The film
explores accountability, unchecked power, and the Avengers’ lasting consequences. Its $250 million production featured extensive international filming, IMAX
cameras for the airport battle, and nearly
</item 16>

<item 17>
Captain America: Civil War
It is the sequel to 2011 's Captain America : The First Avenger and 2014 's Captain America : The Winter Soldier , and the thirteenth film in the Marvel
Cinematic Universe ( MCU ) . The film is directed by Anthony and Joe Russo , with a screenplay by Christopher Markus & Stephen McFeely , and features an
ensemble cast , including Chris Evans , Robert Downey Jr. , Scarlett Johansson , Sebastian Stan , Anthony Mackie , Don Cheadle , Jeremy Renner , Chadwick
Boseman , Paul Bettany , Elizabeth Olsen , Paul Rudd , Emily VanCamp , Tom Holland , Frank Grillo , William Hurt , and Daniel Brühl . In Captain America : Civil
War , disagreement over international oversight of the Avengers fractures them into opposing factions -- one led by Steve Rogers and the other by Tony Stark .
Development of Civil War began in late 2013 when Markus and McFeely began writing the screenplay , which borrows concepts from the 2006 comic book storyline ``
Civil War '' , while also focusing on story and character elements from the previous Captain America films to conclude the trilogy .
</item 17>

<item 18>
Captain America: Civil War began filming April 27, 2015, at Atlanta’s Pinewood Studios under the working title *Sputnik*, with additional Georgia locations
standing in for Lagos, Avengers headquarters, MIT, and Berlin. Production wrapped April 4, 2016. Daniel Brühl played Helmut Zemo; Elizabeth Olsen returned as
Scarlet Witch, and Marisa Tomei appeared as Aunt May. Nearly 20 effects studios contributed, including Lola VFX, which de-aged Robert Down
</item 18>

<item 19>
Captain America: Civil War
The next month , it was revealed that the film would be converted to 3D in post-production , and that Brühl would be playing Helmut Zemo . Additionally ,
Elizabeth Olsen revealed she would reprise her role in the film as Wanda Maximoff / Scarlet Witch . Filming ( edit ) Film set for Captain America : Civil War in
Downtown Atlanta Principal photography began on April 27 , 2015 , in Fayette County , Georgia at Pinewood Atlanta Studios , under the working title Sputnik .
Other filming locations in the Atlanta metropolitan area included the Buckhead district of Atlanta ; the Peachtree Christian Church in Midtown Atlanta ;
Downtown Atlanta , including an area near Philips Arena known as The Gulch , which served as the market in Lagos ; Norcross , Georgia ; Porsche 's headquarters
in Atlanta at Aerotropolis Atlanta , which served as the Avengers ' headquarters in the film ; and the Atlanta Civic Center , which served as the IFID (
Institute for Infectious Diseases ) laboratory in Lagos ; the latter 's interiors doubled as MIT , and a third part was used for a Berlin location .
</item 19>

<item 20>
Directed by Anthony and Joe Russo, Captain America: Civil War continued The Winter Soldier’s political themes and Steve Rogers–Bucky Barnes relationship, while
introducing a major conflict involving the Accords and Iron Man. Filmed in Georgia and Germany in 2015, it used IMAX digital 2D cameras for its airport battle
and nearly 20 visual-effects studios. After enthusiastic early footage and a widely discussed trailer, it premiered April 12, 2016, and opened May 6. The
</item 20>
=== END ITEM id=a4226f6957b2f0f9 ===
