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

=== ITEM id=0f4a03a7ad10dbff ===
Gold sentences and facts:
Sentence 0: Chance 's friend Pat Wheeler ( Ward Bond ) and his wagon train of supplies stop in town , with a young gunslinger , Colorado Ryan ( Ricky Nelson ) , riding guard . Inside the jail , Stumpy ( Walter Brennan ) , Chance 's game - legged deputy , keeps watch over the jail and Joe , who knows that Stumpy holds an old grudge against Joe 's wealthy and powerful brother . Joe warns his jailers that Nathan Burdette will not like how his brother is being treated .
  Fact 0.0: Pat Wheeler is Chance's friend.
  Fact 0.1: Pat Wheeler is played by Ward Bond.
  Fact 0.2: Pat Wheeler has a wagon train of supplies.
  Fact 0.3: Pat Wheeler and his wagon train of supplies stop in town.
  Fact 0.4: Colorado Ryan is a young gunslinger.
  Fact 0.5: Colorado Ryan is played by Ricky Nelson.
  Fact 0.6: Colorado Ryan is riding guard as Pat Wheeler's wagon train stops in town.
  Fact 0.7: Joe is in the jail.
  Fact 0.8: Stumpy is played by Walter Brennan.
  Fact 0.9: Stumpy is Chance's game-legged deputy.
  Fact 0.10: Stumpy keeps watch over the jail.
  Fact 0.11: Stumpy keeps watch over Joe.
  Fact 0.12: Joe knows that Stumpy holds an old grudge against Joe's wealthy and powerful brother.
  Fact 0.13: Joe's brother is wealthy and powerful.
  Fact 0.14: Joe warns his jailers.
  Fact 0.15: Joe warns his jailers that Nathan Burdette will not like how Joe, Nathan's brother, is being treated.
Sentence 1: Walter Brennan as Stumpy
  Fact 1.0: Walter Brennan plays the character Stumpy.

Retrieved items:
<item 1>
Rio Bravo (film)
Others get the drop on Chance , whose rifle is just out of reach . From inside the hotel , acting on Colorado 's instructions , Feathers throws a flower pot
through a window a moment after Colorado steps out on the porch , distracting the Burdette men . Colorado quickly throws Chance 's rifle to him and the two men
shoot the three Burdette hands . Chance decides to have his men hole up in the jail , as it will take several more days for the United States Marshal to arrive
to take Joe to the Presidio . Dude 's nerves are shot , but as he is about to take a drink , the sound of `` The Cutthroat Song '' played by Burdette 's
musicians steels his resolve . He and Chance go to the hotel to round up additional supplies , but Carlos and Consuela are captured by Burdette 's men , who
trick Chance into charging and falling over a rope tied at the bottom of the stairs . Dude and Feathers are unable to help . Chance is ordered to take the men
to the jail to let Joe go .
</item 1>

<item 2>
Rio Bravo (film)
Dude believes the man has muddy boots , but everyone in the bar has clean boots . Two of Burdette 's men suggest Dude needs a drink and one throws a silver
dollar into a spittoon . The bartender puts a beer on the bar , but Dude notices blood dripping into the glass from above . He turns , fires , and kills the
shooter . Chance goes back to the hotel to sleep . Without his knowledge , Feathers stands guard at the door to keep him safe , then returns to her room when he
awakens . Chance discovers what she did and advises that she should leave on the next stagecoach . Nathan Burdette ( John Russell ) arrives in town with his men
, intent on seeing his brother Joe . Dude is standing guard and confiscating all guns . One of Burdette 's men ignores him until Dude cuts one of his horse 's
reins with a single shot . Nathan agrees to turn in their guns until they leave . Carlos says Feathers will not get on the stagecoach . She tells the sheriff
she does not want to leave , then gives him a kiss .
</item 2>

<item 3>
Rio Bravo (film)
John Carpenter 's 1976 film Assault on Precinct 13 , though not a remake of Rio Bravo , was inspired by the film . Carpenter borrowed some elements from the
earlier film 's plot , but set it in 1970s Los Angeles . He also paid homage to the original film by using the pseudonym `` John T. Chance '' , the name of
Wayne 's character , for his editing credit . This film was also remade in 2005 by Jean - Francois Richet , starring Ethan Hawke , Laurence Fishburne , Gabriel
Byrne , Maria Bello , Drea de Matteo , John Leguizamo , Brian Dennehy , and Ja Rule , moving the film 's setting to Detroit . Ghosts of Mars , a 2001 film also
by Carpenter , retains many of the elements that were developed in Rio Bravo and Assault on Precinct 13 , but takes place in a science - fiction setting .
</item 3>

<item 4>
Rio Bravo (film)
Retrieved 2016 - 08 - 19 . CS1 maint : BOT : original - url status unknown ( link ) Jump up ^ `` Dell Four Color # 1018 '' . Grand Comics Database . Jump up ^
Dell Four Color # 1018 at the Comic Book DB Further reading ( edit ) Byman , Jeremy ( 2004 ) . Showdown at High Noon . Metuchen : Scarecrow Press . ISBN 0 -
8108 - 4998 - 4 . McCarthy , Todd ( 2000 ) . Howard Hawks . New York : Grove Press . ISBN 0 - 8021 - 3740 - 7 . Roberts , Randy ( 1997 ) . John Wayne . Lincoln
: University of Nebraska Press . ISBN 0 - 8032 - 8970 - 7 . Wood , Robin ( 2006 ) . Howard Hawks . Detroit : Wayne State University Press . ISBN 0 - 8143 - 3276
- 5 . Wood , Robin ( 2003 ) . Rio Bravo . London : BFI Pub .
</item 4>

<item 5>
Rio Bravo (film)
In this film , Robert Mitchum played the Dean Martin role , Arthur Hunnicutt the Walter Brennan character , and James Caan the Ricky Nelson role . Hawks again
named the Nelson / Caan character after a state ( in this case , Mississippi ) and in a wry , humorous twist on the original film , Hawks made him inept with
firearms , but skilled with a knife . The second remake , Rio Lobo , was made in 1970 with a plot much further off the original mold , starting with the absence
of a lawman - turned - drunkard character . This began with a Confederate train robbery of a Union gold shipment during the American Civil War , then moved to a
postwar Texas county thoroughly controlled by a rich , arrogant rancher . The heroes , with the exception of an old man similar to Brennan and Hunnicutt 's
characters in the previous pictures ( Jack Elam here ) , were complete outsiders . Along with Wayne and Elam , this movie starred Mexican film star Jorge Rivero
( as Frenchie ) , Christopher Mitchum ( Robert Mitchum 's son ) , and Jennifer O'Neill .
</item 5>

<item 6>
Rio Bravo (film)
raˈtʃon ) , Spanish for `` big drunk '' ) , enters a saloon but can not afford a drink . Joe Burdette ( Claude Akins ) , brother of rancher Nathan Burdette ,
watches as a barfly ( Myron Healey ) , tosses a silver dollar into a spittoon . Presidio County , Texas , Sheriff John T. Chance ( John Wayne ) appears and
kicks the spittoon away , looking at Dude with disgust . Dude is shamed by his plight and takes out his anger on Chance , knocking him out with an ax handle .
Joe begins punching Dude , then shoots and kills an unarmed bystander who tries to intervene . Joe heads to his brother 's saloon , where a bloody Chance comes
to arrest him for the murder of the bystander . Another patron draws his gun on Chance , but Dude shoots the gun out of the man 's hand . Joe is locked up in
the local jail . Chance is willing to deputize Dude , provided he can stay sober . Both remember how good with a gun Dude used to be .
</item 6>

<item 7>
Rio Bravo (film)
Rio Bravo is generally regarded as one of Hawks ' best , and is notable for its long opening scene which contains no dialogue . The film received favorable
reviews , and was successful , taking in over US $ 5.5 million . The musical score was composed by Dimitri Tiomkin . His score includes the hauntingly ominous
`` El Degüello '' theme , which is heard several times . The Colorado character identifies the tune as `` The Cutthroat Song '' . He relates that the song was
played on the orders of General Antonio López de Santa Anna to the Texans holed up in the Alamo , to signify that no quarter would be given to them . The tune
was used the following year in Wayne 's film , The Alamo . Composer Ennio Morricone recalled that director Sergio Leone asked him to write `` Dimitri Tiomkin
music '' for A Fistful of Dollars . The trumpet theme is similar to Tiomkin 's `` Degüello '' ( the Italian title of Rio Bravo was Un dollaro d'onore , A Dollar
of Honor ) .
</item 7>

<item 8>
Rio Bravo (film)
Inspirations ( edit ) Feathers ' dialogue was occasionally inspired by the character of `` Slim '' ( Lauren Bacall ) in the 1944 To Have and Have Not , as when
, after the first kiss , she says : `` It 's better when two people do it , '' recalling the phrase `` It 's even better when you help ; '' and again later when
she says , `` I 'm hard to get -- you 're going to have to say you want me , '' recalling Slim 's `` I 'm hard to get , Steve -- all you have to do is ask me .
'' L'homme à l'étoile d'argent ( The Man with the Silver Star ) , a 1969 album from the French comics series Lt. Blueberry was directly inspired by Rio Bravo .
The plot is virtually the same . Blueberry plays the role of sheriff John T. Chance ; McClure , a whiskey - adoring old man , combines the roles of Dude and
Stumpy ; Dusty plays the role of Colorado ; Miss March , the teacher , plays the role of a less morally challenged Feathers ; and instead of the Burdettes , it
has the Bass brothers .
</item 8>

<item 9>
Rio Bravo (film)
( 1962 ) Man 's Favorite Sport ? ( 1964 ) Red Line 7000 ( 1965 ) El Dorado ( 1966 ) Rio Lobo ( 1970 ) VIAF : 316751659 GND : 4764446 - 1 SUDOC : 104486708 BNF :
cb145169957 ( data ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=Rio_Bravo_(film)&oldid=817646117 '' Categories : 1959 films English - language
films 1950s Western ( genre ) films American Western ( genre ) films American buddy films Films scored by Dimitri Tiomkin Films about alcoholism Films directed
by Howard Hawks Films set in Texas Films shot in Arizona Films shot in California Screenplays by Leigh Brackett Warner Bros.
</item 9>

<item 10>
Rio Bravo (film)
The film was taken more seriously by independent British critics such as Robin Wood , who rated it as his top film of all time and wrote a book on it in 2003
for the British Film Institute , publishers of Sight & Sound . It now has a 100 % Rotten Tomatoes rating and was the second highest - ranking Western in the
2012 Sight & Sound critics ' poll of the greatest films ever made . In 2008 , the American Film Institute nominated this film for its Top 10 Western Films list
. Remakes and inspirations ( edit ) Remakes ( edit ) Howard Hawks went on to make two loose variations of Rio Bravo , on both occasions under a different title
. Both of these remakes were directed by Hawks , both starred John Wayne , and in each case , the script was written by Leigh Brackett . All involve lawmen
working against an entrenched criminal element , partially by `` holing up '' in their jailhouses . The first remake , El Dorado , was filmed in 1966 , but its
release was held up by Paramount until the late summer of 1967 .
</item 10>

<item 11>
Rio Bravo (film)
Chance is ordered to take the men to the jail to let Joe go . He is reluctant to do so , but Dude implores Chance to cooperate , saying that Stumpy is alone and
has no food or water to hold out very long . The remaining Burdette men at the hotel take Dude hostage and Nathan Burdette offers to trade him later for Joe .
Stumpy opens fire at the jail , holding off Burdette 's men . Chance and Colorado then take Joe to make the trade for Dude at a warehouse , leaving Stumpy
behind because of his bad leg . During the trade , walking in opposite directions , Dude tackles Joe and they scuffle while a gunfight erupts . Stumpy turns up
and helps even the odds . Dude overpowers Joe . The lawmen throw dynamite sticks at the warehouse where Burdette and his men are based , shooting the sticks to
explode them . After a few explosions rock the warehouse , the criminals surrender . All is quiet in town as Chance gets reacquainted with Feathers , who models
a skimpy new costume she will be wearing in her new job singing at the hotel .
</item 11>

<item 12>
Rio Bravo (film)
In Rio Bravo , Chance is surrounded by allies -- a deputy who is brave and good with a gun , despite recovering from alcoholism ( Dude ) , a young untried but
self - assured gunfighter ( Colorado ) , a limping `` crippled '' old man who is doggedly loyal ( Stumpy ) , a Mexican innkeeper ( Carlos ) , his wife (
Consuela ) , and an attractive young woman ( Feathers ) -- and repeatedly turns down aid from anyone he does not think is capable of helping him , though in the
final shootout they come to help him anyway . `` Who 'll turn up next ? '' Wayne asks amid the gunfire , to which Colorado replies : `` Maybe the girl with
another flower pot . '' Reception ( edit ) In the United Kingdom , Rio Bravo was not originally even reviewed for Sight & Sound ; in August 1976 , Leslie
Halliwell gave the film two out of four stars , describing it as a `` cheerfully overlong and slow - moving Western '' that was nevertheless `` very watchable
for those with time to spare '' .
</item 12>

<item 13>
Rio Bravo (film)
McCampbell , the film is about the sheriff of the town of Rio Bravo , Texas , who arrests the brother of a powerful local rancher to help his drunken deputy /
friend . With the help of a cripple and a young gunfighter , they hold off the rancher 's gang . Rio Bravo was filmed on location at Old Tucson Studios outside
Tucson , Arizona , in Technicolor . In 2014 , Rio Bravo was deemed `` culturally , historically , or aesthetically significant '' by the Library of Congress and
selected for preservation in the National Film Registry . Contents ( hide ) 1 Plot 2 Cast 3 Production 4 High Noon debate 5 Reception 6 Remakes and inspirations
6.1 Remakes 6.2 Inspirations 7 Music 8 Comic book adaption 9 See also 10 References 11 Further reading 12 External links Plot ( edit ) In the town of Rio Bravo
, Texas , sheriff 's deputy Dude ( Dean Martin ) , who has acquired the contemptuous nickname Borrachón ( pronounced ( bo.
</item 13>

<item 14>
Rio Bravo (film)
Because the film starred a crooner , Martin , and a teen idol , Nelson , Hawks included three songs in the soundtrack . Before the big showdown , in the jail
house , Martin sings `` My Rifle , My Pony , and Me '' ( which contained new lyrics to a Tiomkin tune that appeared in Red River ) accompanied by Nelson , after
which Nelson sings a brief version of `` Get Along Home , Cindy '' , accompanied by Martin and Brennan . Over the closing credits , Martin , backed by the
Nelson Riddle Orchestra , sings a specially composed song , `` Rio Bravo '' , written by Tiomkin with lyrics by Paul Francis Webster . Nelson later paid homage
to both the film and his character , Colorado , by including the song `` Restless Kid '' on his 1959 LP , Ricky Sings Again . Members of the Western Writers of
America chose `` My Rifle , My Pony , and Me '' as one of the Top 100 Western songs of all time . A brief clip from Rio Bravo was among the archive footage
later incorporated into the opening sequence of Wayne 's last film , The Shootist , to illustrate the backstory of Wayne 's character .
</item 14>

<item 15>
Rio Bravo (film)
Both remember how good with a gun Dude used to be . Chance 's friend Pat Wheeler ( Ward Bond ) and his wagon train of supplies stop in town , with a young
gunslinger , Colorado Ryan ( Ricky Nelson ) , riding guard . Inside the jail , Stumpy ( Walter Brennan ) , Chance 's game - legged deputy , keeps watch over the
jail and Joe , who knows that Stumpy holds an old grudge against Joe 's wealthy and powerful brother . Joe warns his jailers that Nathan Burdette will not like
how his brother is being treated . A mysterious woman nicknamed Feathers ( Angie Dickinson ) is in the saloon , playing poker . In the meantime , Dude and
Chance patrol the town . Hotel owner Carlos ( Pedro Gonzalez - Gonzalez ) stops the sheriff , saying Wheeler has been talking too much about Chance needing help
. In the saloon , Chance implores Wheeler to stop , as it will draw attention from the wrong people . Wheeler suggests that Colorado could be of assistance ,
but Colorado politely declines , saying he wants to `` mind my own business '' . Colorado also promises not to start any trouble without telling the sheriff
first .
</item 15>

<item 16>
Rio Bravo (film)
Rio Bravo ( film ) - wikipedia Rio Bravo ( film ) Jump to : navigation , search For other uses , see Rio Bravo . Rio Bravo Theatrical release poster Directed by
Howard Hawks Produced by Howard Hawks Screenplay by Jules Furthman Leigh Brackett Based on `` Rio Bravo '' by B.H. McCampbell Starring John Wayne Dean Martin
Ricky Nelson Angie Dickinson Walter Brennan Ward Bond John Russell Music by Dimitri Tiomkin Cinematography Russell Harlan Edited by Folmar Blangsted Production
company Warner Bros . Distributed by Warner Bros . Release date March 18 , 1959 ( 1959 - 03 - 18 ) ( USA ) Running time 141 minutes Country United States
Language English Box office $5.2 million ( est . US / Canada rentals ) Rio Bravo is a 1959 American Western film produced and directed by Howard Hawks and
starring John Wayne , Dean Martin , Ricky Nelson , Angie Dickinson , Walter Brennan , and Ward Bond . Written by Jules Furthman and Leigh Brackett , based on
the short story `` Rio Bravo '' by B.H.
</item 16>

<item 17>
Rio Bravo (film)
She tells the sheriff she does not want to leave , then gives him a kiss . He indicates if he were not in such a fix at the jail , things between them might be
different . Colorado visits the jail to tell Chance the meaning of a song , `` Degüello '' , or `` The Cutthroat Song '' , that Nathan is paying men to play at
his saloon . The song , reported to have been played by Antonio López de Santa Anna 's men at the siege of the Alamo , indicates that `` no quarter '' will be
given to one 's enemy , no mercy . Dude is trying hard to stay sober . He is given back his guns ( the ones he had before he left town , sold by Dude , but
bought back by Chance ) , as well as some clothes he left behind . The next morning , while Dude is standing guard at the town entryway , four Burdette men
attack him from behind and tie him up in a stable . Others get the drop on Chance , whose rifle is just out of reach .
</item 17>

<item 18>
Rio Bravo (film)
Rio Bravo . London : BFI Pub . ISBN 0 - 85170 - 966 - 4 . External links ( edit ) Wikimedia Commons has media related to Rio Bravo . Rio Bravo at the American
Film Institute Catalog Rio Bravo on IMDb Rio Bravo at AllMovie Rio Bravo at the TCM Movie Database Rio Bravo at Rotten Tomatoes ( hide ) Films directed by
Howard Hawks The Road to Glory ( 1926 ) Fig Leaves ( 1926 ) Cradle Snatchers ( 1927 ) Paid to Love ( 1927 ) A Girl in Every Port ( 1928 ) Fazil ( 1928 ) The Air
Circus ( 1928 ) Trent 's Last Case ( 1929 ) The Dawn Patrol ( 1930 ) The Criminal Code ( 1931 ) Scarface ( 1932 ) The Crowd Roars ( 1932 ) Tiger Shark ( 1932 )
Today We Live ( 1933 ) The Prizefighter and the Lady ( 1933 ) Viva Villa !
</item 18>

<item 19>
Rio Bravo (film)
After a pair of sheer tights comes floating from a window to the street , a delighted Stumpy retrieves it , but Dude cautions him to mind his own business .
Cast ( edit ) John Wayne and Angie Dickinson in Rio Bravo John Wayne as John T. Chance Dean Martin as Dude Ricky Nelson as Colorado / Ryan Angie Dickinson as
Feathers Walter Brennan as Stumpy Ward Bond as Pat Wheeler John Russell as Nathan Burdette Pedro Gonzalez Gonzalez as Carlos Robante Estelita Rodriguez as
Consuela Robante Claude Akins as Joe Burdette Joseph Shimada as Burt Malcolm Atterbury and Harry Carey Jr. also receive a screen credit in the film 's opening ,
but their scenes were deleted from the final film . Production ( edit ) Ricky Nelson performing the song `` Get Along Home , Cindy '' in Rio Bravo Exteriors for
the film were shot at Old Tucson Studios , just outside Tucson . Filming took place in the summer of 1958 , and the movie 's credits gave 1958 as the year of
production , although the film was not released until 1959 .
</item 19>

<item 20>
Rio Bravo (film)
The Nest , a 2002 film by Florent Emilio Siri , starring Samy Naceri , Benoît Magimel , Nadia Farès , Pascal Greggory , and Sami Bouajila , is a quasi-remake of
Assault on Precinct 13 . Borrachón : A Prequel to Rio Bravo , by Kevin Cullen , 2016 . This book is a prequel to the Rio Bravo story and film and provides the
complete background leading up to the classic tale . Music ( edit ) `` My Rifle , My Pony and Me '' -- sung by Dean Martin and Ricky Nelson `` Cindy '' -- sung
by Ricky Nelson , Dean Martin and Walter Brennan `` Rio Bravo '' -- sung by Dean Martin ( end credits ) Comic book adaption ( edit ) Dell Four Color # 1018 (
June 1959 ) See also ( edit ) List of American films of 1959 John Wayne filmography El Dorado ( 1966 ) Rio Lobo ( 1970 ) References ( edit ) Jump up ^ `` 1959 :
Probable Domestic Take '' , Variety , 6 January 1960 p. 34 .
</item 20>
=== END ITEM id=0f4a03a7ad10dbff ===

=== ITEM id=24fd68bccda655c0 ===
Gold sentences and facts:
Sentence 0: Karl Hermann Frank (24 January 1898 – 22 May 1946) was a prominent Sudeten German Nazi official in Czechoslovakia prior to and during World War II and an SS-"Obergruppenführer".
  Fact 0.0: Karl Hermann Frank's life dates are 24 January 1898 to 22 May 1946.
  Fact 0.1: Karl Hermann Frank was a prominent Sudeten German Nazi official in Czechoslovakia.
  Fact 0.2: Karl Hermann Frank was a Nazi official in Czechoslovakia prior to World War II.
  Fact 0.3: Karl Hermann Frank was a Nazi official in Czechoslovakia during World War II.
  Fact 0.4: Karl Hermann Frank was an SS-Obergruppenführer.
Sentence 1:  Until April 1942, it was the highest commissioned SS rank, inferior only to "Reichsführer-SS" (Heinrich Himmler or RFSS, which was the internal SS-abbreviation for Himmler) Translated as "senior group leader", the rank of "Obergruppenführer" was senior to "Gruppenführer".
  Fact 1.0: Until April 1942, the Obergruppenführer rank was the highest commissioned SS rank.
  Fact 1.1: Until April 1942, the Obergruppenführer rank was inferior only to Reichsführer-SS.
  Fact 1.2: Reichsführer-SS was the SS rank held by Heinrich Himmler.
  Fact 1.3: RFSS was the internal SS abbreviation for Himmler.
  Fact 1.4: Obergruppenführer translates as senior group leader.
  Fact 1.5: The rank of Obergruppenführer was senior to Gruppenführer.

Retrieved items:
<item 1>
Ludwig Beck
Ludwig August Theodor Beck (29 June 1880 – 21 July 1944) was a German general and Chief of the German General Staff during the early years of the Nazi regime in
Germany before World War II.

 Ludwig Beck was never a member of the Nazi Party, though in the early 1930s he supported Adolf Hitler's forceful denunciation of the Versailles Treaty and
belief in the need for Germany to rearm.

 Beck had grave misgivings regarding the Nazi demand that all German officers swear an oath of fealty to the person of Hitler in 1934, though he believed that
Germany needed strong government and that Hitler could successfully provide this so long as he was influenced by traditional elements within the military rather
than the SA and SS.
</item 1>

<item 2>
List of Generalobersts
Generaloberst, in English Colonel General, was, in Germany and Austria-Hungary—the German "Reichswehr" and "Wehrmacht", the Austro-Hungarian Common Army, and
the East German National People's Army, as well as the respective police services—the second highest general officer rank, ranking above full general but below
general field marshal.

 It was equivalent to "Generaladmiral" in the "Kriegsmarine" until 1945, or to Flottenadmiral in the "Volksmarine" until 1990.

 The rank was the highest ordinary military rank and the highest military rank awarded in peacetime; the higher rank of general field marshal was only awarded
in wartime by the head of state.

 In general, a Generaloberst had the same privileges as a general field marshal.
</item 2>

<item 3>
Obergruppenführer
Obergruppenführer (] , "senior group leader") was a Nazi Party paramilitary rank that was first created in 1932 as a rank of the "Sturmabteilung" (SA), and
adopted by the "Schutzstaffel" (SS) one year later.

 Until April 1942, it was the highest commissioned SS rank, inferior only to "Reichsführer-SS" (Heinrich Himmler or RFSS, which was the internal SS-abbreviation
for Himmler) Translated as "senior group leader", the rank of "Obergruppenführer" was senior to "Gruppenführer".

 A similarly named rank of "Untergruppenführer" existed in the SA from 1929 to 1930 and as a title until 1933.

 In April 1942, the new rank of "SS-Oberst-Gruppenführer" was created which was above "Obergruppenführer" and below "Reichsführer-SS".
</item 3>

<item 4>
Alfred Jodl
Alfred Josef Ferdinand Jodl (   ; 10 May 1890 – 16 October 1946) was a German general and war criminal during World War II, who served as the Chief of the
Operations Staff of the Armed Forces High Command (Oberkommando der Wehrmacht).
</item 4>

<item 5>
Karl Hermann Frank
Karl Hermann Frank (24 January 1898 – 22 May 1946) was a prominent Sudeten German Nazi official in Czechoslovakia prior to and during World War II and an
SS-"Obergruppenführer".

 He was tried, convicted and executed after World War II for his role in organizing the massacres of the people of the Czech villages of Lidice and Ležáky.
</item 5>

<item 6>
Karl Anselm, 4th Prince of Thurn and Taxis
Karl Anselm, 4th Prince of Thurn and Taxis, full German name: "Karl Anselm Fürst von Thurn und Taxis" (2 June 1733, Frankfurt am Main, Free Imperial City of
Frankfurt, Holy Roman Empire – 13 November 1805, Winzer bei Regensburg, Electorate of Bavaria, Holy Roman Empire) was the fourth Prince of Thurn and Taxis,
Postmaster General of the Imperial Reichspost, and Head of the Princely House of Thurn and Taxis from 17 March 1773 until his death on 13 November 1805.

 Karl Anselm served as "Prinzipalkommissar" at the Perpetual Imperial Diet in Regensburg for Joseph II, Holy Roman Emperor and Francis II, Holy Roman Emperor
from 1773 to 1797.
</item 6>

<item 7>
Karlfried Graf Dürckheim
Karl Friedrich Alfred Heinrich Ferdinand Maria Graf Eckbrecht von Dürckheim-Montmartin (24 October 1896 – 28 December 1988) was a German diplomat,
psychotherapist and Zen Master.

 A veteran of World War I, he was introduced to Zen Buddhism early in life.

 After obtaining a doctorate in psychology, he became an avid supporter of the Nazi Party.

 Following World War II he was imprisoned in Japan which transformed him spiritually.

 Upon returning to Germany he became a leading proponent of the Western esoteric spiritual tradition, synthesizing teachings from Christian Mysticism, Depth
Psychology and Zen Buddhism.
</item 7>

<item 8>
Rudolf Plajner
Dr. Rudolf Plajner (April 5, 1901 in Prostějov, Moravia – June 23, 1987) was declared the Chief Scout of the newly unified Czech Scouts and Guides association
called Junák, after its inception on January 22, 1939.

 Junák was abolished by force and Scouting prohibited by German State Secretary Karl Hermann Frank during the Nazi occupation of Czechoslovakia on October 28,
1940.

 After World War II, the association was reborn.

 His function was confirmed at the third Junák council or meeting (cs:sněm) in 1968, and served in this function until the end of his life.
</item 8>

<item 9>
Herbert Büchs
Herbert Büchs (20 November 1913 – 19 May 1996) was a Lieutenant General of the German Air Force and a former Luftwaffe staff officer in Nazi Germany's
Oberkommando der Wehrmacht (OKW) during World War II.

 As second adjutant to General Alfred Jodl with the rank of Major he is notable for being present in the conference room when the 20 July plot bomb exploded in
1944.
</item 9>

<item 10>
Karl Helm
Karl Helm (full name Karl Hermann Georg Helm, born 19 May 1871 in Karlsruhe, died 9 September 1960 in Marburg) was a German medievalist, Germanist and religious
studies scholar.
</item 10>

<item 11>
Walter Dornberger
Major-General Dr. Walter Robert Dornberger (6 September 1895 – 27 June 1980) was a German Army artillery officer whose career spanned World War I and World War
II.

 He was a leader of Nazi Germany's V-2 rocket program and other projects at the Peenemünde Army Research Center.
</item 11>

<item 12>
Field marshal
Field marshal (or field-marshal, abbreviated as FM) ( , ) is a very senior military rank, ordinarily senior to the general officer ranks.

 Usually it is the highest rank in an army, and when it is, few (if any) persons are appointed to it.

 It is considered as a five-star rank (OF-10) in modern-day armed forces in many countries.

 Promotion to the rank of field marshal in many countries historically required extraordinary military achievement by a general (a wartime victory).

 However, the rank has also been used as a divisional command rank and also as a brigade command rank.

 Examples of the different uses of the rank include Austria-Hungary, Prussia and Germany for an extraordinary achievement; Spain and Mexico for a divisional
command (Spanish: "mariscal de campo" ); and France, Portugal and Brazil for a brigade command (French: "maréchal de camp" , Portuguese: "marechal de campo" ).
</item 12>

<item 13>
Helmuth von Moltke the Younger
Helmuth Johann Ludwig von Moltke (] ; 23 May 1848 – 18 June 1916), also known as Moltke the Younger, was a nephew of "Generalfeldmarschall" (Field Marshal)
Helmuth Karl Bernhard von Moltke and served as the Chief of the German General Staff from 1906 to 1914.

 The two are often differentiated as "Moltke the Elder" and "Moltke the Younger".
</item 13>

<item 14>
Ferdinand Jodl
Ferdinand Alfred Friedrich Jodl (28 November 1896 – 9 June 1956) was a German general during World War II who commanded the Mountain Corps Norway during the
Petsamo–Kirkenes Offensive.

 He was the brother of Alfred Jodl, Chief of the Operations Staff of the OKW.

 Ferdinand Jodl was acquitted by a German court.
</item 14>

<item 15>
Hasso von Wedel (general)
Hasso von Wedel (20 November 1898 – 3 January 1961) was a German general who commanded the Wehrmacht Propaganda Troops during World War II.

 He was directly subordinate to the head of OKW Operations Staff ("Wehrmachtführungsstab, WFSt.")

, General Alfred Jodl.

 Wedel's Propaganda Department had control over the propaganda units and served to mediate between them and the Reich Propaganda Ministry of Joseph Goebbels.
</item 15>

<item 16>
Hermann von Thile
Karl Hermann von Thile (born December 19, 1812 in Berlin, died December 26, 1889 in Berlin) was a German diplomat, and the first Foreign Secretary of Germany
and head of the Foreign Office (21 March 1871 – 30 September 1872).
</item 16>

<item 17>
Friedrich Jeckeln
Friedrich Jeckeln (2 February 1895 – 3 February 1946) was a high-ranking official in the SS of Nazi Germany who served as an SS and Police Leader in the
occupied Soviet Union during World War II.

 Jeckeln was the commander of one of the largest collection of "Einsatzgruppen" and was personally responsible for ordering and organizing the deaths of over
100,000 Jews, Slavs, Romani, and other "undesirables".

 After the end of World War II, Jeckeln was convicted for his crimes by a Soviet military tribunal in Riga, Latvia and executed in 1946.
</item 17>

<item 18>
Frank A. Armstrong
Frank Alton Armstrong Jr. (May 24, 1902 – August 20, 1969) was a lieutenant general of the United States Air Force.

 As a brigadier general in the United States Army Air Forces during World War II, he was the inspiration for the main character in the novel and subsequent
film, "Twelve O'Clock High."

 After the war, he held a variety of senior leadership positions prior to and following the establishment of the USAF as an independent service in 1947.

 Promoted to major general in 1950, he advanced to lieutenant general in 1956 and retired at that rank in 1962.
</item 18>

<item 19>
German General Staff
The German General Staff, originally the Prussian General Staff and officially Great General Staff ("Großer Generalstab"), was a full-time body at the head of
the Prussian Army and later, the German Army, responsible for the continuous study of all aspects of war, and for drawing up and reviewing plans for
mobilization or campaign.

 It existed unofficially from 1806, and was formally established by law in 1814, the first general staff in existence.

 It was distinguished by the formal selection of its officers by intelligence and proven merit rather than patronage or wealth, and by the exhaustive and
rigorously structured training which its staff officers undertook.

 Its rise and development gave the German armed forces a decisive strategic advantage over their adversaries for nearly a century and a half.
</item 19>

<item 20>
Franz Halder
Franz Halder (30 June 1884 – 2 April 1972) was a German general and the chief of the "Oberkommando des Heeres" staff (OKH, Army High Command) from 1938 until
September 1942, when he was dismissed after frequent disagreements with Adolf Hitler.

 Until December 1941 Halder's military position corresponded to the old Chief of the General Staff position, which during World War I had been the highest
military office in the German Imperial Army.

 Halder's diary during his time as chief of OKH General Staff has been a source for authors that have written about such subjects as Hitler, World War II and
the Nazi Party.

 In William Shirer's "The Rise and Fall of the Third Reich", Halder's diary is cited hundreds of times.
</item 20>
=== END ITEM id=24fd68bccda655c0 ===

=== ITEM id=810252daafd7558b ===
Gold sentences and facts:
Sentence 0: `` The Gift of the Magi '' is a short story , written by O. Henry ( a pen name for William Sydney Porter ) , about a young husband and wife and how they deal with the challenge of buying secret Christmas gifts for each other with very little money . As a sentimental story with a moral lesson about gift - giving , it has been a popular one for adaptation , especially for presentation at Christmas time . The plot and its twist ending are well - known , and the ending is generally considered an example of comic irony . It was allegedly written at Pete 's Tavern on Irving Place in New York City .
  Fact 0.0: The Gift of the Magi is a short story.
  Fact 0.1: The Gift of the Magi was written by O. Henry.
  Fact 0.2: O. Henry is a pen name for William Sydney Porter.
  Fact 0.3: The Gift of the Magi is about a young husband and wife.
  Fact 0.4: The husband and wife deal with the challenge of buying secret Christmas gifts for each other with very little money.
  Fact 0.5: The Gift of the Magi is a sentimental story with a moral lesson about gift-giving.
  Fact 0.6: The Gift of the Magi has been a popular story for adaptation.
  Fact 0.7: The Gift of the Magi has been especially popular for presentation at Christmas time.
  Fact 0.8: The plot of The Gift of the Magi is well-known.
  Fact 0.9: The twist ending of The Gift of the Magi is well-known.
  Fact 0.10: The ending of The Gift of the Magi is generally considered an example of comic irony.
  Fact 0.11: The Gift of the Magi was allegedly written at Pete's Tavern on Irving Place in New York City.

Retrieved items:
<item 1>
The Gift of the Magi
LiteraryTraveler.com . Jump up ^ Не буду гангстером , дорогая Jump up ^ Mickey 's Once Upon A Christmas on IMDb Jump up ^ O. Henry on IMDb Jump up ^ Raincoat on
IMDb Jump up ^ The Gift of the Magi ( 2014 ) - IMDb Jump up ^ Darovete Na Vlahvite ( 2013 ) - IMDb Jump up ^ St. Germain , Mark ; Courts , Randy ( 1984 ) . The
Gifts of the Magi . New York : Dramatists Play Service , Inc . ISBN 978 - 0 - 8222 - 1461 - 8 Jump up ^ Watch A Trump Christmas from Saturday Night Live on
NBC.com , retrieved 2017 - 08 - 03 External links ( edit ) Wikisource has original text related to this article : The Gift of the Magi `` The Gift of the Magi
'' by O.
</item 1>

<item 2>
The Gift of the Magi
Unusually late , Jim walks in and immediately stops short at the sight of Della , who had previously prayed that she was still pretty to Jim . Della then admits
to Jim that she sold her hair to buy him his present . Jim gives Della her present -- an assortment of combs , useless now that her hair is short . Della then
shows Jim the chain she bought for him , to which Jim says he sold his watch to get the money to buy her combs . Although Jim and Della are now left with gifts
that neither one can use , they realize how far they are willing to go to show their love for each other , and how priceless their love really is . The story
ends with the narrator comparing the pair 's mutually sacrificial gifts of love with those of the Biblical Magi .
</item 2>

<item 3>
The Gift of the Magi
It was allegedly written at Pete 's Tavern on Irving Place in New York City . The story was initially published in The New York Sunday World under the title ``
Gifts of the Magi '' on December 10 , 1905 . It was first published in book form in the O. Henry Anthology The Four Million in April 1906 . Contents ( hide ) 1
Summary 2 Adaptations 3 References 4 External links Summary ( edit ) Mr. James Dillingham Young ( `` Jim '' ) and his wife , Della , are a couple living in a
modest apartment . On Christmas Eve , with only $1.87 in hand , and desperate to find a gift for Jim , Della sells her hair for $20 to a nearby hairdresser
named Madame Sofronie , and eventually finds a platinum pocket watch fob chain for Jim 's watch for $21 . Satisfied with the perfect gift for Jim , Della runs
home and begins to prepare pork chops for dinner . At 7 o'clock , Della sits at a table near the door , waiting for Jim to come home .
</item 3>

<item 4>
The Gift of the Magi
Adaptations ( edit ) The story has been adapted to films , The Sacrifice ( 1909 ) , Love 's Surprises Are Futile ( 1916 ) , The Gift of the Magi ( 1917 ) , a
segment of O. Henry 's Full House ( 1952 ) , The Gift of Love ( 1978 ) , The Gift of the Magi ( 1958 ) , Dary magów ( Poland , 1972 ) , Christmas Eve on Sesame
Street ( 1978 ) , I 'll not be a gangster , love ( Не буду гангстером , дорогая / Nebūsiu gangsteriu , brangioji , USSR , 1978 ) , Mickey 's Once Upon a
Christmas ( 1999 ) , The Gift of the Magi ( 2004 ) and the short film for the Irish band The Script in 2010 called For the First Time . Love , another French
movie , based some of its scenes on this story . Raincoat ( 2004 ) , a Hindi film directed by Rituparno Ghosh is an adaptation of the story .
</item 4>

<item 5>
The Gift of the Magi
Joni Mitchell wrote and performed , but never recorded , a song based on the story . The opening sketch of the December 10 , 1988 episode of Season 14 of
Saturday Night Live reimagines `` The Gift of the Magi '' as Donald and Ivana Trump ( played by Phil Hartman and Jan Hooks ) selling their yacht Princess and
estate Mar - a-Lago , each in order to pay for a gift intended to adorn the other . References ( edit ) Jump up ^ `` The Gift of the Magi is published -- This
Day in History -- 4 / 10 / 1906 '' . history.com. 2011 . Retrieved November 16 , 2011 . Jump up ^ `` O'Henry and The Gift of the Magi '' . LiteraryTraveler.com
.
</item 5>

<item 6>
The Gift of the Magi
The special premiered on HBO on December 17 , 1978 . The special later aired on ABC in 1980 and on Nickelodeon in the 1990s . The special features several
original songs written by songwriter Paul Williams . The sketch comedy show Studio C contains a skit called `` Gift of the Magi '' in which Jim and Della argue
over their gift - giving . The television series My Little Pony : Friendship is Magic has the episode `` The Gift of the Maud Pie '' in which Pinkie Pie gives
Maud a perfect gift , costing her the confetti - using Party Cannon . Maud 's gift in return was confetti for the cannon of which Pinkie Pie had sold . Radio
drama series Adventures in Odyssey features a comedic adaptation of this story in its episode `` Gifts for Madge & Guy '' The animated sketch comedy series
Robot Chicken features a parody of the story in its fourth season , except that Jim does not sell his watch and instead buys Della lingerie , much to her
consternation . Joni Mitchell wrote and performed , but never recorded , a song based on the story .
</item 6>

<item 7>
The Gift of the Magi
Henry Award William Sidney Porter House O. Henry House and Museum O. Henry Hall O. Henry 's Full House ( 1952 ) Strictly Business ( 1962 ) The Trust That Went
Bust Retrieved from `` https://en.wikipedia.org/w/index.php?title=The_Gift_of_the_Magi&oldid=816945958 '' Categories : 1906 short stories Christmas short
stories Irony Short stories by O. Henry Short stories adapted into films Works originally published in the New York World Hidden categories : Pages using
deprecated image syntax Articles with LibriVox links Talk Contents About Wikipedia Wikisource Deutsch فارسی 한국어 Հայերեն 日本 語 ਪੰਜਾਬੀ Português Русский Simple
English Slovenščina Tagalog Українська Tiếng Việt 中文 Edit links This page was last edited on 24 December 2017 , at 22 : 11 . Text is available under the
Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 7>

<item 8>
The Gift of the Magi
The Gift of the Magi - wikipedia The Gift of the Magi Jump to : navigation , search This article is about the short story . For the Magi that visited baby Jesus
, see Biblical Magi . For other uses , see The Gift of the Magi ( disambiguation ) . `` The Gift of the Magi '' Author O. Henry Country United states Language
English Genre ( s ) Short story Published in The Four Million Publication type Anthology Publication date December 10 , 1905 ( newspaper ) ; April 10 , 1906 (
book ) `` The Gift of the Magi '' is a short story , written by O. Henry ( a pen name for William Sydney Porter ) , about a young husband and wife and how they
deal with the challenge of buying secret Christmas gifts for each other with very little money . As a sentimental story with a moral lesson about gift - giving
, it has been a popular one for adaptation , especially for presentation at Christmas time . The plot and its twist ending are well - known , and the ending is
generally considered an example of comic irony . It was allegedly written at Pete 's Tavern on Irving Place in New York City .
</item 8>

<item 9>
Santa Claus
Traditions and rituals Chimney tradition Steen 's The Feast of Saint Nicholas The tradition of Santa Claus entering dwellings through the chimney is shared by
many European seasonal gift - givers . In pre-Christian Norse tradition , Odin would often enter through chimneys and fire holes on the solstice . In the
Italian Befana tradition , the gift - giving witch is perpetually covered with soot from her trips down the chimneys of children 's homes . In the tale of Saint
Nicholas , the saint tossed coins through a window , and , in a later version of the tale , down a chimney when he finds the window locked . In Dutch artist Jan
Steen 's painting , The Feast of Saint Nicholas , adults and toddlers are glancing up a chimney with amazement on their faces while other children play with
their toys . The hearth was held sacred in primitive belief as a source of beneficence , and popular belief had elves and fairies bringing gifts to the house
through this portal . Santa 's entrance into homes on Christmas Eve via the chimney was made part of American tradition through the poem `` A Visit from St.
Nicholas '' where the author described him as an elf .
</item 9>

<item 10>
Santa Claus
country Traditions Advent calendar Advent candle Advent wreath Boar 's Head Feast Candle arches Cards Carols by Candlelight Cavalcade of Magi Crackers
Decorations Events and celebrations Feast of the Seven Fishes Flying Santa Google Santa Tracker Hampers Las Posadas Letters Lights Markets Meals and feasts
Moravian star Nine Lessons and Carols NORAD Tracks Santa Nutcrackers dolls Ornaments Parades list Piñatas Pyramids Räuchermann Seals Secret Santa Spanbaum
Stamps Stockings Tree Twelve Days Wassailing Windows Yule Goat Yule log By country Australia and New Zealand Denmark Germany Hawaii Hungary Iceland Indonesia
Ireland Mexico Norway Philippines Poland Romania Russia Scotland Serbia Sweden Ukraine Music Carols list Hit singles UK Hit singles US Music books Carols for
Choirs The Oxford Book of Carols The New Oxford Book of Carols Piae Cantiones Other media Films Poetry `` Old Santeclaus with Much Delight '' `` A Visit from
St. Nicholas '' Television specials Yule Log In modern society Advent Conspiracy Black Friday ( partying ) Black Friday ( shopping ) Bronner 's Christmas
Wonderland Christmas club Christmas creep Christmas Day ( Trading ) Act 2004 Christmas Lectures Christmas Mountains Christmas truce Controversies Cyber Monday
Economics Giving Tuesday El
</item 10>

<item 11>
The Gift of the Magi
The Greek film directed by Ismene Daskarolis ( 2014 ) places it in the economical crisis of Greece today . The Mexican film Nosotros los pobres includes this
tale as a small sub-plot . There is also a Bulgarian short film adaptation known as `` Darovete na vlahvite '' ( 2013 ) directed by Ivan Abadjiev . An off -
Broadway musical version entitled The Gifts of the Magi premiered at Lamb 's Theatre in New York City in 1984 . Written by Mark St. Germain and Randy Courts ,
the play is regularly produced in schools and regional theaters . In 1955 , in The Honeymooners episode 13 of season 1 , `` ' Twas the Night Before Christmas ''
involves Ralph looking for the perfect present for Alice for Christmas . Without money , he pawns his prized bowling ball to buy her an expensive gift , only to
find out in the end that she bought him a custom bowling ball bag .
</item 11>

<item 12>
Santa Claus
Nicholas '' where the author described him as an elf . Christmas Eve rituals Santa Claus waves to children from an annual holiday train in Chicago . In the
United States and Canada , children traditionally leave Santa a glass of milk and a plate of cookies ; in Britain and Australia , he is sometimes given sherry
or beer , and mince pies instead . In Denmark , Norway and Sweden , it is common for children to leave him rice porridge with cinnamon sugar instead . In
Ireland it is popular to give him Guinness or milk , along with Christmas pudding or mince pies . In Hungary , St. Nicolaus ( Mikulás ) comes on the night of 5
December and the children get their gifts the next morning . They get sweets in a bag if they were good , and a golden colored birch switch if not . On
Christmas Eve `` Little Jesus '' comes and gives gifts for everyone . In Slovenia , Saint Nicholas ( Miklavž ) also brings small gifts for good children on the
eve of 6 December .
</item 12>

<item 13>
Santa Claus
Hello fellow Santas , Once again we had an informative and fun gathering . Ten Santas were in attendance and we were happy to welcome Karilyn Curran , the chair
person of our up and coming Santa Luncheon for 2011 ... Fashion Show : ... Jonathan Meath ... Jump up ^ `` Understanding What Christmas Gifts Mean to Children
'' by Jenniina Halkoaho and Pirjo Laaksonnen , pages 248 -- 255 in `` Young Consumers '' and their reference to the 1994 article by Otnes , Cele , Kyungseung
Kim , and Young Chan Kim . `` Yes , Virginia , There is a Gender Difference : Analyzing Children 's Requests to Santa Claus . '' in the Journal of Popular
Culture , Vol. 28 , no . 1 ( Summer 1994 ) , pp. 17 -- 29 ^ Jump up to : `` Santa Claus receives more than six million letters annually and growing , 20 Dec
2007 '' . Asian Tribune . Retrieved 12 December 2010 . ^ Jump up to : `` No small job for postal elves , 15 Dec 2010 '' . Universal Postal Union -- UPU .
</item 13>

<item 14>
The Gift of the Magi
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 14>

<item 15>
The Gift of the Magi
In 1992 , in Rugrats episode 27 `` The Santa Experience '' , Phil does n't know what to get Lil , so Angelica convinces him to give up his precious Reptar to
get Lil markers for her Color Me book , and then convinces Lil to give up the Color Me book to get a space helmet for Phil 's Reptar even though Angelica was
now in possession of it . The twins both believe the sacrifice is the greatest gift of all , leaving Angelica in bitter Christmas spirits until she returns the
original gifts . The Squirrel Nut Zippers song `` Gift of the Magi '' from their 1998 album Christmas Caravan is a duet sung from the point of view of both Jim
and Della . Emmet Otter 's Jug - Band Christmas , which is a twist on `` The Gift of the Magi '' , is a children 's storybook by Russell Hoban which was first
published in 1971 . In 1977 , Muppet creator Jim Henson produced a one - hour television adaptation of the story , filmed in Toronto for HBO in the United
States and CBC in Canada .
</item 15>

<item 16>
The Gift of the Magi
Henry The Gift of the Magi public domain audiobook at LibriVox O'Henry's `` The Gift of the Magi '' : Common Core Exemplar from NEH 's EDSITEment `` The Gift of
the Magi '' study guide , teacher resources , themes , quotes ( hide ) O. Henry Short stories `` The Duplicity of Hargraves '' ( 1902 ) `` A Retrieved
Reformation '' ( 1903 ) `` The Cop and the Anthem '' ( 1904 ) `` The Gift of the Magi '' ( 1905 ) `` Conscience in Art '' ( 1907 ) `` The Last Leaf '' ( 1907 )
`` The Third Ingredient '' ( 1908 ) `` The Ransom of Red Chief '' ( 1910 ) `` Makes the Whole World Kin '' ( 1911 ) Novels Cabbages and Kings ( 1904 ) Story
collections The Four Million ( 1906 ) Roads of Destiny ( 1909 ) Whirligigs ( 1910 ) Waifs and Strays ( 1917 ) Related O. Henry Award William Sidney Porter House
O. Henry House and Museum O. Henry Hall O.
</item 16>

<item 17>
Santa Claus
Stephen 's Day Sol Invictus Yule In Christianity Biblical Magi Adoration of the Magi Adoration of the Shepherds Advent Angel Gabriel Annunciation Annunciation
to the shepherds Baptism of the Lord Bethlehem Christingle Christmastide Epiphany Herod the Great Jesus Joseph Mary Massacre of the Innocents flight into Egypt
Nativity Fast Nativity of Jesus in art in later culture Nativity scene Saint Nicholas Star of Bethlehem Twelfth Night In folklore Badalisc La Befana Belsnickel
Caganer Christkind Ded Moroz Elves Father Christmas Grýla Jack Frost Joulupukki Knecht Ruprecht Korvatunturi Krampus Mikulás Miner 's figure Mrs. Claus Nisse /
Tomte North Pole Old Man Winter Olentzero Père Fouettard Père Noël Rudolph the Red - Nosed Reindeer Saint Lucy Santa 's reindeer Santa 's workshop Sinterklaas
Tió de Nadal Vertep Yule Cat Yule Lads Zwarte Piet Gift - bringers Saint Nicholas Santa Claus List of Christmas gift - bringers by country Traditions Advent
calendar Advent candle Advent wreath Boar 's Head Feast Candle arches Cards
</item 17>

<item 18>
Santa Claus
Nicholas gave only to those who were needy and that today Santa Claus seems to be more about conspicuous consumption : Our jolly old Saint Nicholas reflects our
culture to a T , for he is fanciful , exuberant , bountiful , over-weight , and highly commercial . He also mirrors some of our highest ideals : childhood
purity and innocence , selfless giving , unfaltering love , justice , and mercy . ( What child has ever received a coal for Christmas ? ) The problem is that ,
in the process , he has become burdened with some of society 's greatest challenges : materialism , corporate greed , and domination by the media . Here , Santa
carries more in his baggage than toys alone ! In the Czech Republic , a group of advertising professionals started a website against Santa Claus , a relatively
recent phenomenon in that country . `` Czech Christmases are intimate and magical . All that Santa stuff seems to me like cheap show business , '' said David
König of the Creative Copywriters Club , pointing out that it is primarily an American and British tradition . `` I 'm not against Santa himself . I 'm against
Santa in my country only . ''
</item 18>

<item 19>
Go Tell It on the Mountain (song)
Yule Cat Yule Lads Zwarte Piet Gift - bringers Saint Nicholas Santa Claus List of Christmas gift - bringers by country Traditions Advent calendar Advent candle
Advent wreath Boar 's Head Feast Candle arches Cards Carols by Candlelight Cavalcade of Magi Crackers Decorations Events and celebrations Feast of the Seven
Fishes Flying Santa Google Santa Tracker Hampers Las Posadas Letters Lights Markets Meals and feasts Moravian star Nine Lessons and Carols NORAD Tracks Santa
Nutcrackers dolls Ornaments Parades list Piñatas Pyramids Räuchermann Seals Secret Santa Spanbaum Stamps Stockings Tree Twelve Days Wassailing Windows Yule Goat
Yule log By country Australia and New Zealand Denmark Germany Hawaii Hungary Iceland Indonesia Ireland Mexico Norway Philippines Poland Romania Russia Scotland
Serbia Sweden Ukraine Music Carols list Hit singles UK Hit singles US Music books Carols for Choirs The Oxford Book of Carols The New Oxford Book of Carols Piae
Cantiones Other media Films Poetry `` Old Santeclaus with Much Delight '' `` A Visit from St. Nicholas '' Television specials Yule Log In modern society Advent
Conspiracy Black Friday ( partying ) Black Friday ( shopping ) Bronner
</item 19>

<item 20>
Go Tell It on the Mountain (song)
Christmas Christmas Eve Children 's Day Boxing Day Nochebuena Saint Nicholas Day St. Stephen 's Day Sol Invictus Yule In Christianity Biblical Magi Adoration of
the Magi Adoration of the Shepherds Advent Angel Gabriel Annunciation Annunciation to the shepherds Baptism of the Lord Bethlehem Christingle Christmastide
Epiphany Herod the Great Jesus Joseph Mary Massacre of the Innocents flight into Egypt Nativity Fast Nativity of Jesus in art in later culture Nativity scene
Saint Nicholas Star of Bethlehem Twelfth Night In folklore Badalisc La Befana Belsnickel Caganer Christkind Ded Moroz Elves Father Christmas Grýla Jack Frost
Joulupukki Knecht Ruprecht Korvatunturi Krampus Mikulás Miner 's figure Mrs. Claus Nisse / Tomte North Pole Old Man Winter Olentzero Père Fouettard Père Noël
Rudolph the Red - Nosed Reindeer Saint Lucy Santa 's reindeer Santa 's workshop Sinterklaas Tió de Nadal Vertep Yule Cat Yule Lads Zwarte Piet Gift - bringers
Saint Nicholas Santa Claus List of
</item 20>
=== END ITEM id=810252daafd7558b ===

=== ITEM id=5d52032346226a90 ===
Gold sentences and facts:
Sentence 0: The Livesey Hall War Memorial commemorates the fallen of World War I and World War II who had been employed by the South Suburban Gas Company of London.
  Fact 0.0: The Livesey Hall War Memorial commemorates the fallen of World War I.
  Fact 0.1: The Livesey Hall War Memorial commemorates the fallen of World War II.
  Fact 0.2: The commemorated fallen had been employed by the South Suburban Gas Company of London.
Sentence 1:  Over 60 million people were killed, which was about 3% of the 1940 world population (est. 2.3 billion).
  Fact 1.0: Over 60 million people were killed.
  Fact 1.1: The deaths were about 3% of the 1940 world population.
  Fact 1.2: The estimated 1940 world population was 2.3 billion.

Retrieved items:
<item 1>
World War II caused an estimated 50–80+ million deaths: 50–55 million civilians and 21–25 million military personnel. Major Pacific battles included Bataan
(1942; mass surrender and Death March), Attu (1943), Saipan (1944), Manila (1945; over 100,000 civilians killed), Guam (1941 defeat, 1944 recapture), and
Okinawa (1945; 82 days). Other conflicts covered include
</item 1>

<item 2>
Masnières Newfoundland Memorial
The Masnières Newfoundland Memorial is a Dominion of Newfoundland war memorial that commemorates the actions of the Royal Newfoundland Regiment during the First
Battle of Cambrai, of World War I.

 Located at the north end of the town of Masnières, France, the memorial commemorates the participation of the Newfoundlanders in the taking and defense of the
town during the First Battle of Cambrai between the 20th of November and 2 December 1917.
</item 2>

<item 3>
Livesey Hall War Memorial
The Livesey Hall War Memorial commemorates the fallen of World War I and World War II who had been employed by the South Suburban Gas Company of London.

 It is also a tribute to those employees who served in the wars.

 The monument was designed and executed by British sculptor Sydney March, of the March family of artists.
</item 3>

<item 4>
Portsmouth Naval Memorial
The Portsmouth Naval Memorial, sometimes known as Southsea Naval Memorial, is a war memorial in Portsmouth, Hampshire, England, on Southsea Common beside
Clarence Esplanade, between Clarence Pier and Southsea Castle.

 The memorial commemorates approximately 25,000 British and Commonwealth sailors who were lost in the World Wars, around 10,000 sailors in the First World War
and 15,000 in the Second World War.

 The memorial features a central obelisk, with names of the dead on bronze plaques arranged around the memorial according to the year of death.
</item 4>

<item 5>
Wood Green War Memorial
The Wood Green War Memorial is located on the High Road, Wood Green, in the London Borough of Haringey.

 It was erected in 1920 and paid for by public subscription of the people of Wood Green to remember the men of the area who died during the First World War.

 It was subsequently adapted to include the dead of the Second World War.

 It is grade II listed with Historic England.
</item 5>

<item 6>
The Great War (documentary)
The Great War is a 26-episode documentary series from 1964 on the First World War.

 The documentary was a co-production of the Imperial War Museum, the British Broadcasting Corporation, the Canadian Broadcasting Corporation and the Australian
Broadcasting Commission.

 The narrator was Michael Redgrave, with readings by Marius Goring, Ralph Richardson, Cyril Luckham, Sebastian Shaw and Emlyn Williams.

 Each episode is  40 minutes long.
</item 6>

<item 7>
World War II casualties
World War II was the deadliest military conflict in history in absolute terms of total casualties.

 Over 60 million people were killed, which was about 3% of the 1940 world population (est. 2.3 billion).

 The tables below give a detailed country-by-country count of human losses.

 World War II fatality statistics vary, with estimates of total deaths ranging from 50 million to more than 80 million.

 The higher figure of over 80 million includes deaths from war-related disease and famine.

 Civilians killed totalled 50 to 55 million, including 19 to 28 million from war-related disease and famine.

 Military deaths from all causes totalled 21 to 25 million, including deaths in captivity of about 5 million prisoners of war.
</item 7>

<item 8>
Arras Flying Services Memorial
The Arras Flying Services Memorial Commonwealth War Graves Commission war memorial in the Faubourg d'Amiens Cemetery, Arras, France.

 The memorial commemorates nearly 1,000 airmen from forces of the Commonwealth who were killed on the Western Front during World War I and who have no known
grave.

 The memorial was designed by Edwin Lutyens, sculpted by William Reid Dick and unveiled by Hugh Trenchard, 1st Viscount Trenchard, Marshal of the Royal Air
Force on 31 July 1932.
</item 8>

<item 9>
Algernon Willis
Admiral of the Fleet Sir Algernon Usborne Willis (17 May 1889 – 12 April 1976) was a Royal Navy officer.

 He served in the First World War and saw action at the Battle of Jutland in May 1916.

 He also served in the Second World War as Commander-in-Chief, South Atlantic in which capacity he led actions against German and Japanese raiding ships.

 He continued his war service as Flag Officer commanding 3rd Battle Squadron and Second in command of the Eastern Fleet and then as Flag Officer commanding
Force H, the force which covered North African Operations, the Allied invasion of Sicily in July 1943 and then the Allied invasion of Italy in September 1943.

 He spent the final years of the war as Commander-in-Chief, Levant, in which capacity he conducted naval operations in support of the Dodecanese Campaign, and
then as Second Sea Lord, in which capacity he arranged the manpower for the campaign in the Pacific Ocean against the Imperial Japanese Navy.

 After the war he served as Commander-in-Chief, Mediterranean Fleet, in which role he was faced with unrest in Mandatory Palestine, before he became
Commander-in-Chief, Portsmouth.
</item 9>

<item 10>
Tower Hill Memorial
The Tower Hill Memorial is a Commonwealth War Graves Commission war memorial on the south side of Trinity Square Gardens, in London, England.

 The memorial commemorates those from the Merchant Navy and fishing fleets who died during both world wars and have "no grave but the sea".

 The memorial was designed by Edwin Lutyens with sculpture work by William Reid Dick, the Second World War extension was designed by Edward Maufe with sculpture
work by Charles Wheeler.
</item 10>

<item 11>
Alamein Memorial
The Alamein Memorial is a Commonwealth War Graves Commission war memorial in the El Alamein War Cemetery, El Alamein, Egypt.

 The memorial commemorates 11,866 Commonwealth forces members who died during World War II.

 The memorial was designed by Hubert Worthington and unveiled by Viscount Montgomery of Alamein on 24 October 1954.
</item 11>

<item 12>
Vietnam War Memorial, Hanoi
The War Memorial in Hanoi is located across the Ba Dinh Square, across the Ho Chi Minh Mausoleum and close to Hanoi Citadel.

 Constructed in 1993 in a fusion of traditional Vietnamese and modernist architecture, the memorial commemorates men and women who sacrificed themselves during
the Second Indochina War.

 The war is known by many names, e.g. as the American War in Vietnam.

 The memorial is a focal point for state functions, commemorating the war dead.
</item 12>

<item 13>
Sikorski Memorial
The Sikorski Memorial in Gibraltar commemorates the 1943 Gibraltar B-24 crash of 4 July 1943 which caused the death of General Władysław Sikorski, the
commander-in-chief of the Polish Army and Prime Minister of the Polish government in exile.

 Fifteen other people also died in the crash, with only the pilot Eduard Prchal surviving.

 The present version of the memorial, unveiled on 4 July 2013, is the third, replacing two earlier memorials erected in 1945 and 2003 near the scene of the
crash.

 It was designed and constructed by a Polish company, using sandstone from Poland brought across Europe to Gibraltar where it now comprises much of the 5 m wide
memorial.
</item 13>

<item 14>
Rainham War Memorial
The Rainham War Memorial commemorates soldiers killed in both World Wars as well as civilian casualties of World War II.
</item 14>

<item 15>
War memorials honor military and civilian dead, including: Livesey Hall’s South Suburban Gas employees (both world wars; Sydney March); Alamein’s 11,866
Commonwealth dead (1954); Rainham’s soldiers and WWII civilians; Portsmouth’s roughly 25,000 sailors; Freetown’s 1,356 Sierra Leonean servicemen; Hanoi’s Second
Indochina War dead (1993); Tower Hill’s merchant seamen and fishers lost at sea; Arr
</item 15>

<item 16>
A military-reference compilation profiles U.S. and Allied commanders, special forces, intelligence officials, organizations, ranks, honors, and memorials. It
surveys major battles and campaigns from the Civil War and World War II—including the Pacific, Mediterranean, Normandy, and Germany—as well as Ia Drang and
later operations. Topics also include WWII casualties, the EA-18G Growler and Australian airbases, naval ships and carriers, and weapons ranging from the
Vickers gun to Pershing II
</item 16>

<item 17>
Imperial War Museum
Imperial War Museums (IWM) is a British national museum organisation with branches at five locations in England, three of which are in London.

 Founded as the Imperial War Museum in 1917, the museum was intended to record the civil and military war effort and sacrifice of Britain and its Empire during
the First World War.

 The museum's remit has since expanded to include all conflicts in which British or Commonwealth forces have been involved since 1914.

 As of 2012, the museum aims "to provide for, and to encourage, the study and understanding of the history of modern war and 'wartime experience'".
</item 17>

<item 18>
Freetown Memorial
The Freetown Memorial is a Commonwealth War Graves Commission war memorial located outside the Secretariate Building in Freetown, Sierra Leone.

 The memorial generally commemorates Soldiers from Sierra Leone who died whilst serving with the Royal West African Frontier Force in West Africa and whose
graves are not known.

 The Freetown Memorial commemorates 1,109 First World War casualties and 247 from the Second World War.
</item 18>

<item 19>
Battle of the Nations (song)
Battle of the Nations is a World War I era song released in 1915.

 E.T. Paull wrote the music and lyrics for the piece.

 The song was published by E.T. Paull Music Co. of New York, New York.

 On the cover, there is a colorful depiction of a battle scene.

 On the borders are seals from different countries, including Japan, Belgium, France, and Germany.

 The song is a "companion piece to the celebrated Napoleon's last charge descriptive march," as stated on the cover.
</item 19>

<item 20>
The entries cover Allied operations across World War II and one ancient battle: the 1943 invasion of Italy (Salerno, Calabria, Taranto); Normandy’s 1944 Epsom
offensive and Gold Beach landings; the 21st Army Group’s campaign in northwest Europe; and the 1945 Allied advance into Germany and southern Germany. Other
events include Operation Barras’s 2000 rescue of British hostages in Sierra Leone, the deadly 1943 Naples post-office bombing
</item 20>
=== END ITEM id=5d52032346226a90 ===
