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

=== ITEM id=4855f0b89dfad136 ===
Gold sentences and facts:
Sentence 0:  He has written a column for "Fortune" magazine for more than twenty years, after having spent a decade at "Esquire".
  Fact 0.0: The person described has written a column for Fortune magazine for more than twenty years.
  Fact 0.1: The person described spent a decade at Esquire before writing for Fortune.
Sentence 1:  Founded in 1933, it flourished during the Great Depression under the guidance of founders Arnold Gingrich, David A. Smart and Henry L. Jackson.
  Fact 1.0: The described publication was founded in 1933.
  Fact 1.1: The described publication flourished during the Great Depression.
  Fact 1.2: The described publication flourished under the guidance of founders Arnold Gingrich, David A. Smart, and Henry L. Jackson.

Retrieved items:
<item 1>
Dick Gordon (sports writer)
Charles Richards Gordon, known as Dick "Scoop" Gordon (January 15, 1911 – December 8, 2008), was an American sports journalist whose works were a regular
feature in venerable sports magazines like "The Sporting News", "Sports Illustrated", and "Baseball Digest".

 After earning his nickname "Scoop" in 1930 by reporting for "The Daily Princetonian" that golfing legend Bobby Jones would be retiring from active competition,
Gordon went on to a sports reporting career which ended in 2008.
</item 1>

<item 2>
Jerry Beck
Jerry Beck (born February 9, 1955 in New York City) is an American animation historian, author, blogger, and video producer.

 The author and/or editor of several books on classic American animation and classic characters, including "The 50 Greatest Cartoons" (1994), "The Animated
Movie Guide" (2005), "Not Just Cartoons: Nicktoons!"

 (2007), "The Flintstones: The Official Guide to the Cartoon Classic" (2011), "The Hanna-Barbera Treasury: Rare Art Mementos from Your Favorite Cartoon
Classics" (2007), "The SpongeBob SquarePants Experience: A Deep Dive into the World of Bikini Bottom" (2013), "Pink Panther: The Ultimate Guide" (2005), and
"Looney Tunes and Merrie Melodies: A Complete Illustrated Guide to the Warner Bros.

 Cartoons" (with Will Friedwald, 1989) alongside "The 100 Greatest Looney Tunes Cartoons" (2010).

 He is also an authority on the making of modern films, with his books detailing the art of "Mr.
</item 2>

<item 3>
Hänt Bild
Hänt Bild is a celebrity magazine published in Sweden.

 The magazine was started in 2003.

 It is part of Aller Media AB.

 It is published on a weekly basis.
</item 3>

<item 4>
The American Mercury
The American Mercury was an American magazine published from 1924 to 1981.

 It was founded as the brainchild of H. L. Mencken and drama critic George Jean Nathan.

 The magazine featured writing by some of the most important writers in the United States through the 1920s and 1930s.

 After a change in ownership in the 1940s, the magazine attracted conservative writers.

 A second change in ownership a decade later turned the magazine into a virulently anti-Semitic publication.

 It was published monthly in New York City.

 The magazine went out of business in 1981, having spent the last 25 years of its existence in decline and controversy.
</item 4>

<item 5>
Stanley Bing
Stanley Bing is the pen name of Gil Schwartz (born May 20, 1951 in New York, NY), a business humorist and novelist.

 He has written a column for "Fortune" magazine for more than twenty years, after having spent a decade at "Esquire".

 He is the author of thirteen books including "What Would Machiavelli Do?"

 and "The Curriculum", a satirical textbook for a business school that also offers lessons on the Web.

 Schwartz is the senior executive vice president of corporate communications and Chief Communications Officer for CBS.
</item 5>

<item 6>
Page 6
Page 6 (subtitled "Atari Users Magazine", and later known as New Atari User) was an independent British publication aimed at users of Atari home computers.

 It was published between 1982 and 1998.

 The computer magazine supported both the Atari 8-bit family of computers (400/800/XL/XE) and the Atari ST range.
</item 6>

<item 7>
VIVmag
VIVmag is one of the earliest exclusively digital, interactive women's lifestyle magazines.

 Launched in 2006 and backed by Canadian industrialist David Harrison Gilmour (the founder of FIJI Water LLC), the bimonthly magazine is distributed by Zinio
Systems, Inc.

 The first issue appeared in January-February 2007.

 There is no print version.

 The paperless title can be viewed in most browsers or downloaded to your computer and read via the Zinio Reader.

 The magazine is based in Thousand Oaks, California.
</item 7>

<item 8>
This Is Bing Crosby
This Is Bing Crosby was a fifteen-minute five times a week daytime radio program featuring Bing Crosby acting as a disc jockey.

 Minute Maid quick frozen concentrated orange juice was promoted on the shows.
</item 8>

<item 9>
H. L. Mencken
Henry Louis Mencken (September 12, 1880 – January 29, 1956) was an American journalist, satirist, cultural critic and scholar of American English.

 Known as the "Sage of Baltimore", he is regarded as one of the most influential American writers and prose stylists of the first half of the twentieth century.

 He commented widely on the social scene, literature, music, prominent politicians and contemporary movements.

 His satirical reporting on the Scopes trial, which he dubbed the "Monkey Trial", also gained him attention.
</item 9>

<item 10>
Allen Klein
Allen Klein (December 18, 1931 July 4, 2009) was an American businessman, music publisher, writers' representative, filmmaker and record label executive, most
noted for his tough persona and aggressive, innovative negotiation tactics, many of which established higher industry standards for compensating recording
artists.

 He founded ABKCO Music & Records Incorporated.

 Klein revolutionized the income potential of recording artists, who previously had been routinely victimized by onerous record company contracts.

 He first scored massive monetary and contractual windfalls for Buddy Knox and Jimmy Bowen, one-hit rockabillies of the late 1950s, then parlayed his early
successes into a position managing Sam Cooke, and eventually managed the Beatles and the Rolling Stones simultaneously, along with many other artists, becoming
one of the most powerful individuals in the music industry during his era.
</item 10>

<item 11>
Bicycling (magazine)
Bicycling is a cycling brand published by Rodale, Inc. in Emmaus, Pennsylvania.

 "Bicycling" claims to be the world’s largest cycling magazine.
</item 11>

<item 12>
World Soccer (magazine)
World Soccer is an English language football magazine published by IPC Media.

 The magazine was established in 1960.

 It specialises in the international football scene.

 Its regular contributing writers include Brian Glanville, Sid Lowe and Tim Vickery.

 "World Soccer" is a member of the European Sports Magazines (ESM), an umbrella group of similar magazines printed in other languages.

 Other members include "A Bola", "Don Balón", "Kicker", "La Gazzetta dello Sport" and "Sport Express".

 The members of this group elect a European "Team of the Month" and a European "Team of the Year".
</item 12>

<item 13>
PC Magazine
PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.

 A print edition was published from 1982 to January 2009.

 Publication of online editions started in late 1994 and continues to this day.
</item 13>

<item 14>
Bumble and bumble
Bumble and bumble Products, LLC is one of 27 brands owned by Estée Lauder Companies, Inc.

 It was founded as a New York City hair salon in 1977 by hairdresser and entrepreneur Michael Gordon.

 The company operates two flagship salons in Manhattan: a midtown location on East 56th Street and on the top two floors of The House of Bumble in the
Meatpacking District.
</item 14>

<item 15>
Computer Magazine
as well as "Computer Magazine" staff writers, and is currently managed and edited by the industry veteran Christopher Swearingin an MCSE and former CIO and
regarded author as well as contributor/reporter for "Computer Magazine" and other publications.
</item 15>

<item 16>
Esquire (magazine)
Esquire is an American men's magazine, published by the Hearst Corporation in the United States.

 Founded in 1933, it flourished during the Great Depression under the guidance of founders Arnold Gingrich, David A. Smart and Henry L. Jackson.
</item 16>

<item 17>
Steve Malzberg
Stephen D. Malzberg (born April 20, 1959) is an American television and radio host, syndicated columnist, and political commentator.

 He is the host of "The Steve Malzberg Show", a cable news and opinion show on Newsmax TV.

 He has also hosted "The Steve Malzberg Show" on various talk radio outlets.
</item 17>

<item 18>
Computer Magazine
"Computer Magazine" is a free publication (in addition to their webcasts and other resources) sponsored by the nonprofit UTCP (United Technology and Computing
Professionals) organization, and as such charges no fees for the publication nor is influenced by advertising, so their reviews are relied on in the industry
and considered unbiased and thorough.

 "Computer Magazine" is one of the early large technology publications and resources available on the web still existent and thriving today and that has
remained independent.

 ComputerMagazine.com is a tech news and resources consolidator that publishes part of the site in a semi-time line/blogging format that is popular among their
wide following of subscriber and non-subscriber readers, allowing readers to respond and comment on various articles.

 Site contributors include many of the well known technology authors, experts and publication sources, content and articles are provided by major technology
syndicators and by external expert technology sources (such as "Computer World", "Information Week", "Network World", "Wired," "Time", etc.)
</item 18>

<item 19>
André Laguerre
Marc André Laguerre (February 21, 1915 – January 18, 1979) was a journalist and magazine editor, best known as the managing editor of "Sports Illustrated" from
1960 to 1974, during which time he oversaw the growth in the magazine from a niche publication to become the industry leader in weekly sports magazines.

 It was under his leadership that the annual "Sports Illustrated Swimsuit Issue" was first published.

 When he retired in 1974, he had been managing editor of the magazine for 704 issues, then a record among magazines published by Time, Inc., SI's parent
company.
</item 19>

<item 20>
Simon &amp; Schuster
Simon & Schuster, Inc. ( ), a subsidiary of CBS Corporation, is an American publishing company founded in New York City in 1924 by Richard Simon and Max
Schuster.

 As of 2016, Simon & Schuster publishes 2,000 titles annually under 35 different imprints.
</item 20>
=== END ITEM id=4855f0b89dfad136 ===

=== ITEM id=07e7f8270aa589b1 ===
Gold sentences and facts:
Sentence 0: John Ernest Crawford ( born March 26 , 1946 ) is an American character actor , singer , and musician . At age 12 , Crawford rose to fame for playing Mark McCain , the son of Lucas McCain ( played by Chuck Connors ) , in the popular ABC Western series , The Rifleman , which originally aired from 1958 to 1963 . Crawford first performed before a national audience as a Mouseketeer .
  Fact 0.0: John Ernest Crawford was born March 26, 1946.
  Fact 0.1: John Ernest Crawford is an American character actor.
  Fact 0.2: John Ernest Crawford is an American singer.
  Fact 0.3: John Ernest Crawford is an American musician.
  Fact 0.4: At age 12, John Ernest Crawford rose to fame for playing Mark McCain.
  Fact 0.5: Mark McCain is the son of Lucas McCain.
  Fact 0.6: Lucas McCain was played by Chuck Connors.
  Fact 0.7: Crawford played Mark McCain in the popular ABC Western series The Rifleman.
  Fact 0.8: The Rifleman originally aired from 1958 to 1963.
  Fact 0.9: John Ernest Crawford first performed before a national audience as a Mouseketeer.

Retrieved items:
<item 1>
Rio Bravo (film)
Dude believes the man has muddy boots , but everyone in the bar has clean boots . Two of Burdette 's men suggest Dude needs a drink and one throws a silver
dollar into a spittoon . The bartender puts a beer on the bar , but Dude notices blood dripping into the glass from above . He turns , fires , and kills the
shooter . Chance goes back to the hotel to sleep . Without his knowledge , Feathers stands guard at the door to keep him safe , then returns to her room when he
awakens . Chance discovers what she did and advises that she should leave on the next stagecoach . Nathan Burdette ( John Russell ) arrives in town with his men
, intent on seeing his brother Joe . Dude is standing guard and confiscating all guns . One of Burdette 's men ignores him until Dude cuts one of his horse 's
reins with a single shot . Nathan agrees to turn in their guns until they leave . Carlos says Feathers will not get on the stagecoach . She tells the sheriff
she does not want to leave , then gives him a kiss .
</item 1>

<item 2>
Rio Bravo (film)
McCampbell , the film is about the sheriff of the town of Rio Bravo , Texas , who arrests the brother of a powerful local rancher to help his drunken deputy /
friend . With the help of a cripple and a young gunfighter , they hold off the rancher 's gang . Rio Bravo was filmed on location at Old Tucson Studios outside
Tucson , Arizona , in Technicolor . In 2014 , Rio Bravo was deemed `` culturally , historically , or aesthetically significant '' by the Library of Congress and
selected for preservation in the National Film Registry . Contents ( hide ) 1 Plot 2 Cast 3 Production 4 High Noon debate 5 Reception 6 Remakes and inspirations
6.1 Remakes 6.2 Inspirations 7 Music 8 Comic book adaption 9 See also 10 References 11 Further reading 12 External links Plot ( edit ) In the town of Rio Bravo
, Texas , sheriff 's deputy Dude ( Dean Martin ) , who has acquired the contemptuous nickname Borrachón ( pronounced ( bo.
</item 2>

<item 3>
Johnny Crawford
His first important break as an actor followed with the title role in a Lux Video Theatre production of `` Little Boy Lost '' , a live NBC broadcast on March 15
, 1956 . He also appeared in the popular Western series The Lone Ranger , in 1956 , in one of the few color episodes of that series . Following that performance
, the young actor worked steadily with many seasoned actors and directors . Freelancing for 2 1 / 2 years , he accumulated almost 60 television credits ,
including featured roles in three episodes of NBC 's The Loretta Young Show and an appearance as Manuel in , `` I Am an American '' , an episode of the
syndicated crime drama Sheriff of Cochise . By the spring of 1958 , he had also performed 14 demanding roles in live teleplays for NBC 's Matinee Theatre ,
appeared on CBS 's sitcom , Mr. Adams and Eve , in the Wagon Train episode `` The Sally Potter Story '' ( in which Martin Milner also appeared ) and on the
syndicated series , Crossroads , Sheriff of Cochise , and Whirlybirds , and made three pilots of TV series .
</item 3>

<item 4>
Howard Hawks’s 1959 Western *Rio Bravo*, starring John Wayne, Dean Martin, Ricky Nelson, Angie Dickinson, and Walter Brennan, follows Sheriff John T. Chance as
he and a small, unlikely team defend their Texas jail and prisoner Joe Burdette from his powerful rancher brother’s gang. The team includes recovering alcoholic
deputy Dude, elderly deputy Stumpy, young gunfighter Colorado, and Feathers. Featuring Dimitri Tiomkin’s score and songs, the film was a commercial and
</item 4>

<item 5>
Rio Bravo (film)
Both remember how good with a gun Dude used to be . Chance 's friend Pat Wheeler ( Ward Bond ) and his wagon train of supplies stop in town , with a young
gunslinger , Colorado Ryan ( Ricky Nelson ) , riding guard . Inside the jail , Stumpy ( Walter Brennan ) , Chance 's game - legged deputy , keeps watch over the
jail and Joe , who knows that Stumpy holds an old grudge against Joe 's wealthy and powerful brother . Joe warns his jailers that Nathan Burdette will not like
how his brother is being treated . A mysterious woman nicknamed Feathers ( Angie Dickinson ) is in the saloon , playing poker . In the meantime , Dude and
Chance patrol the town . Hotel owner Carlos ( Pedro Gonzalez - Gonzalez ) stops the sheriff , saying Wheeler has been talking too much about Chance needing help
. In the saloon , Chance implores Wheeler to stop , as it will draw attention from the wrong people . Wheeler suggests that Colorado could be of assistance ,
but Colorado politely declines , saying he wants to `` mind my own business '' . Colorado also promises not to start any trouble without telling the sheriff
first .
</item 5>

<item 6>
Johnny Crawford (born 1946 in Los Angeles) is an American actor, singer, and musician who began as an original Disney Mouseketeer. He became famous as Mark
McCain, son of Chuck Connors’s character in ABC’s *The Rifleman* (1958–1963), earning an Emmy nomination at 13. His acting credits include *El Dorado*, *Hawaii
Five-O*, and *Little House on the Prairie*. As a singer, he scored four Billboard Top
</item 6>

<item 7>
Rio Bravo (film)
Because the film starred a crooner , Martin , and a teen idol , Nelson , Hawks included three songs in the soundtrack . Before the big showdown , in the jail
house , Martin sings `` My Rifle , My Pony , and Me '' ( which contained new lyrics to a Tiomkin tune that appeared in Red River ) accompanied by Nelson , after
which Nelson sings a brief version of `` Get Along Home , Cindy '' , accompanied by Martin and Brennan . Over the closing credits , Martin , backed by the
Nelson Riddle Orchestra , sings a specially composed song , `` Rio Bravo '' , written by Tiomkin with lyrics by Paul Francis Webster . Nelson later paid homage
to both the film and his character , Colorado , by including the song `` Restless Kid '' on his 1959 LP , Ricky Sings Again . Members of the Western Writers of
America chose `` My Rifle , My Pony , and Me '' as one of the Top 100 Western songs of all time . A brief clip from Rio Bravo was among the archive footage
later incorporated into the opening sequence of Wayne 's last film , The Shootist , to illustrate the backstory of Wayne 's character .
</item 7>

<item 8>
Johnny Crawford
He played a young deputy Billy Norris , in The Big Valley episode `` The Other Face Of Justice '' in 1969 . While enlisted in the United States Army for two
years , Crawford worked on training films as a production coordinator , assistant director , script supervisor , and occasional actor . His rank was sergeant at
the time of his honorable discharge in December 1967 . In 1968 , Crawford played a soldier wanted for murder in `` By the Numbers '' , an episode of the popular
TV series Hawaii Five - O . The Resurrection of Broncho Billy was a USC student film Crawford agreed to do as a favor to his close friend , producer John
Longenecker . It won the 1970 Academy Award for Best Live Action Short Subject . The Naked Ape was a partially animated 1973 feature film starring Crawford and
Victoria Principal , produced by Hugh Hefner . In 1976 , Johnny Crawford co-starred as Ben Shelby in the tenth episode of season three of Little House on the
Prairie , `` The Hunters '' . In 1985 , Crawford appeared as Noah Paisley , sheriff 's deputy , in an episode of Murder , She Wrote .
</item 8>

<item 9>
Josh Stewart
William LaMontagne Jr . Recurring role , 11 episodes 2008 Raising the Bar Dan Denton Episode : `` Hang Time '' ER Daniel Episode : `` Under Pressure '' 2009 CSI
: Miami Colin Astor Episode : `` Smoke Gets in Your CSI 's '' Southland Vid Holmes Episode : `` Unknown Trouble '' The Mentalist Harlan McAdoo Episode : `` The
Scarlett Letter '' Ghost Whisperer Robert Wharton Episode : `` Living Nightmare '' 2010 -- 11 No Ordinary Family Joshua Recurring role , 14 episodes 2012 Grimm
Bill Episode : `` The Bottle Imp '' The Walking Dead : Cold Storage Chase Web series , 4 episodes 2016 Lewis and Clark Reuben Field Pre-production , television
miniseries 2017 - present Shooter Solotov Recurring role References ( edit ) Jump up ^ `` Josh Stewart : Credit Listings '' . TV.com . Archived from the
original on December 2 , 2009 . Retrieved May 27 , 2009 . ^ Jump up to : `` Josh Stewart Featured Star on New FX Show Dirt '' . WVWC.edu . January 11 , 2007 .
</item 9>

<item 10>
Johnny Crawford
The third pilot , which was made as an episode of Dick Powell 's Zane Grey Theater , was picked up by ABC and the first season of The Rifleman began filming in
July 1958 . Crawford was nominated for an Emmy Award , at age 13 , for his role as Mark McCain , the son of Lucas McCain , played by Chuck Connors , in the Four
Star Television series The Rifleman , which originally aired from 1958 to 1963 . Throughout The Rifleman 's five seasons , a remarkable on - screen chemistry
existed between Connors and Crawford in the depiction of their father - son relationship . They were still close friends when Connors died on November 10 , 1992
, and Crawford gave a eulogy at Connors ' memorial service . During the late 1950s and early 1960s , Crawford had wide popularity with American teenagers and a
recording career that generated four Billboard Top 40 hits , including the single , `` Cindy 's Birthday '' , which peaked at number 8 , in 1962 .
</item 10>

<item 11>
Johnny Crawford
Johnny Crawford - wikipedia Johnny Crawford Jump to : navigation , search For the Canadian ice hockey player and coach , see Johnny Crawford ( ice hockey ) .
Johnny Crawford Johnny Crawford in The Rifleman ( 1961 ) John Ernest Crawford ( 1946 - 03 - 26 ) March 26 , 1946 ( age 72 ) Los Angeles , California , U.S.
Occupation Actor , singer , musician , band leader Years active 1954 -- 96 Spouse ( s ) Charlotte Crawford ( 1995 -- present ) ( separated ) Relatives Robert L.
Crawford , Jr. ( brother ) Website Johnny Crawford fansite Johnny Crawford and Chuck Connors in The Rifleman ( 1960 ) John Ernest Crawford ( born March 26 ,
1946 ) is an American character actor , singer , and musician . At age 12 , Crawford rose to fame for playing Mark McCain , the son of Lucas McCain ( played by
Chuck Connors ) , in the popular ABC Western series , The Rifleman , which originally aired from 1958 to 1963 . Crawford first performed before a national
audience as a Mouseketeer .
</item 11>

<item 12>
Rio Bravo (film)
In this film , Robert Mitchum played the Dean Martin role , Arthur Hunnicutt the Walter Brennan character , and James Caan the Ricky Nelson role . Hawks again
named the Nelson / Caan character after a state ( in this case , Mississippi ) and in a wry , humorous twist on the original film , Hawks made him inept with
firearms , but skilled with a knife . The second remake , Rio Lobo , was made in 1970 with a plot much further off the original mold , starting with the absence
of a lawman - turned - drunkard character . This began with a Confederate train robbery of a Union gold shipment during the American Civil War , then moved to a
postwar Texas county thoroughly controlled by a rich , arrogant rancher . The heroes , with the exception of an old man similar to Brennan and Hunnicutt 's
characters in the previous pictures ( Jack Elam here ) , were complete outsiders . Along with Wayne and Elam , this movie starred Mexican film star Jorge Rivero
( as Frenchie ) , Christopher Mitchum ( Robert Mitchum 's son ) , and Jennifer O'Neill .
</item 12>

<item 13>
The Last Man on Earth (TV series)
His grave indicates that he was born in 1978 and died in 2023 . Jon Hamm as Darrell ( season 3 ) , a man who sails to Malibu with Pat and Lewis but is shot and
killed by Melissa in the ensuing confusion on their intentions . Laura Dern as Catherine ( season 3 ) , Pamela 's socialite friend , who purchases a bunker to
hide from the virus , but ultimately succumbs to it before she can enter . Timothy V. Murphy as Benjamin Brinton ( season 3 ) , Pamela 's husband , who dies
from the virus . Jack Black as Rear Admiral Roy Billups ( season 4 ) , a United States Navy officer and Pamela 's lover whom Pat shoots before she finally kills
Pat outright . Background and production ( edit ) The show originated from the writing team of Phil Lord and Christopher Miller , who had the idea initially for
a feature film . They approached longtime collaborator and former Saturday Night Live cast member Will Forte with the premise , who `` took a spark to it and
took it in his own direction '' , according to Miller . He was partially inspired by the series Life After People .
</item 13>

<item 14>
Homestead Acts
Wheeler Outlaws Billy the Kid Black Bart `` Curly Bill '' Brocius Butch Cassidy Billy Clanton Ike Clanton Bill Dalton Bill Doolin John Wesley Hardin Johnny
Ringo Jesse James Tom Ketchum Frank McLaury Tom McLaury Joaquin Murrieta Cochise County Cowboys Belle Starr Soapy Smith Sundance Kid Cole Younger Soldiers and
scouts Frederick Russell Burnham Kit Carson `` Buffalo Bill '' Cody Texas Jack Omohundro James C. Cooney George Crook George Armstrong Custer Samuel P.
Heintzelman Tom Horn Calamity Jane Luther Kelly Ranald S. Mackenzie Charley Reynolds Philip Sheridan Al Sieber Others John Jacob Astor William H. Boring
Jonathan R. Davis George Flavel C.S. Fly John Joel Glanton George E. Goodfellow Doc Holliday Seth Kinman Nat Love Sylvester Mowry Emperor Norton Annie Oakley
Thomas William Sweeny Jack Swilling Native Americans Apache Arapaho Arikara Assiniboine ( Nakota ) Blackfoot Cahuilla Cayuse Cheyenne Chinook Chippewa ( Ojibwe
) Caddo Cocopah Comanche Crow Dakota Five Civilized Tribes Hidatsa
</item 14>

<item 15>
Josh Stewart
After Third Watch was cancelled , Stewart started filming a movie entitled Lenexa , 1 Mile ( released on DVD as Full Count ) , alongside William Baldwin ,
Michael Beach , Jennifer Hall , Timothy Ryan Hensel , Chris Klein , Austin Nichols , Jason Ritter , Michael Rooker , and Paul Wesley . This was also the
directing debut of Jason Wiles . After filming wrapped , Stewart began filming a new television series starring Courteney Cox Arquette entitled Dirt , for the
FX Network , where he played the character of Holt McLaren . On June 8 , 2008 , Cox Arquette announced that Dirt had been cancelled . During the 2010 - 2011
season , he appeared as Joshua in ABC 's No Ordinary Family . Most recently Josh Stewart has been on the USA Network series Shooter ( TV series ) ( season 2 ) .
He plays opposite Ryan Phillippe 's character Bob Lee Swagger . Josh portrays Solotov , a Chechen master sniper with whom Bob Lee has tangled with . A show
based on the 2007 film of the same name and the novel `` Point of Impact '' by Stephen Hunter .
</item 15>

<item 16>
The Deer Hunter
I 'd been working 20 hours a day for a month . I got on the plane the next day , and I went back to Manhattan and my carpenter job . '' Deeley 's reaction to
the revised script ( edit ) Deeley felt the revised script , now called The Deer Hunter , broke fresh ground for the project . The protagonist in the Redeker /
Garfinkle script , Merle , was an individual who sustained a bad injury in active service and was damaged psychologically by his violent experiences , but was
nevertheless a tough character with strong nerves and guts . Cimino and Washburn 's revised script distilled the three aspects of Merle 's personality and
separated them out into three distinct characters . They became three old friends who grew up in the same small industrial town and worked in the same steel
mill , and in due course were drafted together to Vietnam . In the original script , the roles of Merle ( later renamed Mike ) and Nick were reversed in the
last half of the film . Nick returns home to Linda , while Mike remains in Vietnam , sends money home to help Steven , and meets his tragic fate at the Russian
roulette table .
</item 16>

<item 17>
Johnny Crawford
Jump up ^ `` Johnny Crawford '' . Scott Stander . Retrieved January 25 , 2014 . Jump up ^ `` Angry Woman -- Victoria Jackson on `` Tonight Show '' b / w `` .
Youtube . Retrieved January 25 , 2014 . Biography portal California portal Los Angeles portal Film portal Television portal Music portal United States Army
portal External links ( edit ) Johnny Crawford on The Rifleman Broncho Billy short film Johnny Crawford 's MySpace site Johnny Crawford on IMDb VIAF : 63364407
LCCN : no91003539 ISNI : 0000 0001 1526 4402 GND : 142142425 SUDOC : 079205798 BNF : cb11219552n ( data ) MusicBrainz : bf40b9eb - 068a - 4bdd - be46 -
ec0b5bd7a177 BNE : XX4832002 SNAC : w6sk5xbc Retrieved from `` https://en.wikipedia.org/w/index.
</item 17>

<item 18>
Rio Bravo (film)
raˈtʃon ) , Spanish for `` big drunk '' ) , enters a saloon but can not afford a drink . Joe Burdette ( Claude Akins ) , brother of rancher Nathan Burdette ,
watches as a barfly ( Myron Healey ) , tosses a silver dollar into a spittoon . Presidio County , Texas , Sheriff John T. Chance ( John Wayne ) appears and
kicks the spittoon away , looking at Dude with disgust . Dude is shamed by his plight and takes out his anger on Chance , knocking him out with an ax handle .
Joe begins punching Dude , then shoots and kills an unarmed bystander who tries to intervene . Joe heads to his brother 's saloon , where a bloody Chance comes
to arrest him for the murder of the bystander . Another patron draws his gun on Chance , but Dude shoots the gun out of the man 's hand . Joe is locked up in
the local jail . Chance is willing to deputize Dude , provided he can stay sober . Both remember how good with a gun Dude used to be .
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
Rio Bravo ( film ) - wikipedia Rio Bravo ( film ) Jump to : navigation , search For other uses , see Rio Bravo . Rio Bravo Theatrical release poster Directed by
Howard Hawks Produced by Howard Hawks Screenplay by Jules Furthman Leigh Brackett Based on `` Rio Bravo '' by B.H. McCampbell Starring John Wayne Dean Martin
Ricky Nelson Angie Dickinson Walter Brennan Ward Bond John Russell Music by Dimitri Tiomkin Cinematography Russell Harlan Edited by Folmar Blangsted Production
company Warner Bros . Distributed by Warner Bros . Release date March 18 , 1959 ( 1959 - 03 - 18 ) ( USA ) Running time 141 minutes Country United States
Language English Box office $5.2 million ( est . US / Canada rentals ) Rio Bravo is a 1959 American Western film produced and directed by Howard Hawks and
starring John Wayne , Dean Martin , Ricky Nelson , Angie Dickinson , Walter Brennan , and Ward Bond . Written by Jules Furthman and Leigh Brackett , based on
the short story `` Rio Bravo '' by B.H.
</item 20>
=== END ITEM id=07e7f8270aa589b1 ===

=== ITEM id=4adf7acd65cf8926 ===
Gold sentences and facts:
Sentence 0: The Data Universal Numbering System, abbreviated as DUNS or D-U-N-S, is a proprietary system developed and regulated by Dun & Bradstreet (D&B) that assigns a unique numeric identifier, referred to as a "DUNS number" to a single business entity.
  Fact 0.0: The Data Universal Numbering System is abbreviated as DUNS or D-U-N-S.
  Fact 0.1: The Data Universal Numbering System is a proprietary system.
  Fact 0.2: The Data Universal Numbering System is developed by Dun & Bradstreet (D&B).
  Fact 0.3: The Data Universal Numbering System is regulated by Dun & Bradstreet (D&B).
  Fact 0.4: The Data Universal Numbering System assigns a unique numeric identifier to a single business entity.
  Fact 0.5: The unique numeric identifier is referred to as a DUNS number.
Sentence 1:  Often referred to as D&B, the company’s database contains more than 265 million business records worldwide.
  Fact 1.0: Dun & Bradstreet is often referred to as D&B.
  Fact 1.1: The company's database contains more than 265 million business records.
  Fact 1.2: The company's database contains business records worldwide.

Retrieved items:
<item 1>
University of Delaware
The University of Delaware (colloquially "UD") is the largest university in Delaware.

 The main campus is in Newark, with satellite campuses in Dover, Wilmington, Lewes, and Georgetown.

 It is considered a large institution with approximately 18,500 undergraduate and 4,500 graduate students. UD is a privately governed university which receives
public funding for being a land-grant, sea-grant, space-grant and urban-grant state-supported research institution.
</item 1>

<item 2>
Bell Labs
Nokia Bell Labs (formerly named AT&T Bell Laboratories, Bell Telephone Laboratories and Bell Labs) is an American research and scientific development company,
owned by Finnish company Nokia.

 Its headquarters are located in Murray Hill, New Jersey, in addition to other laboratories around the rest of the United States and in other countries.
</item 2>

<item 3>
Animal Demography Unit
The Animal Demography Unit (ADU) is a formally recognized research unit of the University of Cape Town (UCT) located within the Department of Biological
Sciences of UCT.

 (The Department of Biological Sciences was formed from the merger of the Department of Botany and the Department of Zoology at the start of the 2013 academic
year).

 The Animal Demography Unit, popularly known as the ADU, was responsible for the management of the First and Second Southern African Bird Atlas Projects SABAP1
and SABAP2.

 The unit has submitted over eight million georeferenced biodiversity records to GBIF.
</item 3>

<item 4>
Dental notation
Dental professionals, in writing or speech, use several different dental notation systems for associating information with a specific tooth.

 The three most common systems are the ISO System, Universal Numbering System, and Palmer notation method.

 The ISO system is used worldwide, and the Universal is used widely in the United States.

 The ISO System can be easily adapted to computerized charting.
</item 4>

<item 5>
Universal Numbering System
The Universal Numbering System is a dental notation system for associating information to a specific tooth, and is commonly used in the United Kingdom.
</item 5>

<item 6>
PIDBA: The Paleoindian Database of the Americas
The Paleoindian Database of the Americas (PIDBA), is a website dedicated to the compilation of projectile point and other relevant data pertaining to
Paleoindian site assemblages across the Americas.

 As of April 2011, the PIDBA database contains information pertaining to locational data (n=29,393), attribute data (n=15,254), and image data (n= ca. 7,500) on
Paleoindian projectile points and other tools in North America and also includes bibliographic references, radiocarbon dates, and maps created making use of
database and GIS data.

 The PIDBA site provides a database that is useful in studying stylistic and morphological variability, lithic raw material usage and procurement strategies,
geographic distributions of technology, and land use strategies during the Paleoindian period, which took place prior to ca. 11,450 cal year BP.

 The PIDBA database also serves a function as an intermediary between academic and advocational archaeologists in the collection and integration of primary
projectile point data.

 Overall, the PIDBA project aims to compile data from multiple sources into a comprehensive database, while simultaneously seeking out and including new data.
</item 6>

<item 7>
Data Universal Numbering System
The Data Universal Numbering System, abbreviated as DUNS or D-U-N-S, is a proprietary system developed and regulated by Dun & Bradstreet (D&B) that assigns a
unique numeric identifier, referred to as a "DUNS number" to a single business entity.

 It was introduced in 1963 to support D&B's credit reporting practice.

 It is standard worldwide.

 DUNS users include the European Commission, the United Nations, and the United States government.

 More than 50 global industry and trade associations recognize, recommend, or require DUNS.

 The DUNS database contains over 250 million entries for businesses throughout the world.
</item 7>

<item 8>
Universal Pictures
Universal Pictures (also referred to as Universal Studios or simply Universal) is an American film studio owned by Comcast through the Universal Filmed
Entertainment Group division of its wholly owned subsidiary NBCUniversal.

 The company was founded in 1912 by Carl Laemmle, Mark Dintenfass, Charles O. Baumann, Adam Kessel, Pat Powers, William Swanson, David Horsley, Robert H.
Cochrane, and Jules Brulatour, and is the oldest surviving film studio in the United States, the world's fourth oldest after Gaumont, Pathé and Nordisk Film,
and the oldest in terms of the overall film market .

 Its studios are located in Universal City, California, and its corporate offices are located in New York City.
</item 8>

<item 9>
Doctor of Business Administration
The Doctor of Business Administration (abbreviated DBA, D.B.A., DrBA, or Dr.B.A.)

 is a research doctorate awarded on the basis of advanced study and research in the field of business administration.

 Along with research skills the doctorate focuses on business intelligence and original theoretical study.

 The D.B.A. is a terminal degree in business administration, and is equivalent to the Ph.D in Business Administration.

 Along with the Ph.D, it represents the highest academic qualification in business administration.

 Successful completion of a D.B.A. or Ph.D in Business Administration is required to gain employment as a full-time, tenure-track university professor or
postdoctoral researcher in the field.

 As with other earned research doctorates, individuals with the degree are awarded the academic title doctor, which is often represented via the English
honorific "Dr." or the post-nominal letters "D.B.A.", "DBA", "Dr.B.A."

, or "DrBA".
</item 9>

<item 10>
New Valley LLC
New Valley LLC is an investment company owned by Vector Group.

 Western Union was renamed New Valley in the early 1990s as the corporate parent of all Western Union related businesses.

 In 1994, New Valley sold its Western Union businesses to First Financial Management (later acquired by First Data) for $1.2 Billion.

 After more than 100 years of being a publicly traded entity, New Valley became a wholly owned subsidiary of Vector Group on December 13, 2005 when Vector Group
acquired the remaining 42.3% of New Valley's common shares that it did not already own.

 New Valley presently has a 70% stake in Douglas Elliman Realty, the largest residential real estate brokerage in the New York metropolitan area.

 The company also has stakes in various hotels and golf courses in the United States.

 In conjunction with the spin-off of its Ladenburg Thalmann subsidiary New Valley retained a 7.6% stake in Ladenburg Thalmann Financial Services, an investment
bank and stock brokerage based in Miami.
</item 10>

<item 11>
The Denver Dry Goods Company
The Denver Dry Goods Company, also known as "The Denver", was established in Denver, Colorado in 1879 by Michael.

 J. McNamara and L.H. Flanders as M.J. McNamara & Company and later The McNamara Dry Goods Company.

 The beginnings of the company can be traced back to 1876 when they had both worked as clerks at another dry goods store in Denver.

 In 1877, McNamara left that store and formed a partnership with Edgar H. Drew.

 After two years, Drew left and L. H. Flanders came on as co-owner.

 In 1893, McNamara turned the store's ownership over to Dennis Sheedy and Charles Kountz and in 1894, the company was reorganized under the name, "Denver Dry
Goods Company".

 For a while it was claimed to be the largest department store west of Chicago.

 A description on one postcard from 1916 read: "The Largest Store in the Central West, 400 Feet long-Seven Acres Floor Area, 1,200 Employees, A $1,500,000
Stock, 15th to 16th on California Street Denver Colorado".
</item 11>

<item 12>
Dun &amp; Bradstreet
Dun & Bradstreet, Inc. () is a company that provides commercial data, analytics and insights for business, headquartered in Short Hills, a community in
Millburn, New Jersey, US.

 It offers a wide range of products, and services for risk and finance, operations and supply, and sales and marketing professionals, as well as research and
insights on global business issues, serving customers in government and industries such as communications, technology, strategic financial services, and
retail/telecommunications/manufacturing markets.

 Often referred to as D&B, the company’s database contains more than 265 million business records worldwide.
</item 12>

<item 13>
Embase
Embase (often styled EMBASE for Excerpta Medica dataBASE) is a biomedical and pharmacological database of published literature designed to support information
managers and pharmacovigilance in complying with the regulatory requirements of a licensed drug.

 Embase, produced by Elsevier, contains over 28 million records from over 8,400 currently published journals from 1947 to the present.

 Through its international coverage, daily updates, and drug indexing with EMTREE, Embase enables tracking and retrieval of drug information in the published
literature.

 Each record is fully indexed and Articles in Press are available for some records and In Process are available for all records, ahead of full indexing.

 Embase's international coverage expands across biomedical journals from 90 countries and is available through a number of database vendors.
</item 13>

<item 14>
H. Donald Wilson
Henry Donald Wilson (Nov. 21, 1923 - November 12, 2006), generally referred to as H. Donald Wilson was a database pioneer and entrepreneur.

 He was also the first president and one of the principal creators of the Lexis legal information system, and Nexis.

 An attorney by training who became an information industry innovator and a venture capital consultant to numerous businesses, Mr. Wilson was also an
internationalist and a conservationist.

 At the time of his death, he was chairman of Lessac Technologies Inc., a text-to-voice software venture based on nearly fifty years of partnership with Arthur
Lessac.
</item 14>

<item 15>
Calypso Ichthyological Database
The Calypso Ichthyological Database numbering system is an open source free repository allowing the unique identification numbering of all fish species with a
six-numeral fixed number.

 This number remains the same throughout any alterations or taxonomic changes to the species' accepted current scientific name and allows for recording of
species data in 32 unique data fields including all previous names in 32 languages.

 It has been in use since 1994 and was pioneered by its inventor, Gerald H. Jennings, with the technical assistance of Terry Hall.

 It is accompanied by a vast photographic library of fish species and is free at the point of use to all researchers and academics.

 Much of the data is also available in published format and online.
</item 15>

<item 16>
University of California, Santa Barbara Library
The University of California, Santa Barbara Library is the university library system of the University of California, Santa Barbara in Santa Barbara,
California.

 The Library includes four facilities: Two libraries (the Main Library and the Music Library) and two annexes (Annex I and Annex II).

 The library has some three million print volumes, 30,000 electronic journals, 34,450 e-books, 900,055 digitized items, five million cartographic items
(including some 467,000 maps and 3.2 million satellite and aerial images), more than 3.7 million pieces of microform, 167,500 sound recordings, and 4,100
manuscripts.

 The Library states that it holds 3.2 mi of manuscript and archival collections.

 According to data collected by the American Library Association, as of July 2010 the UC Santa Barbara Library holds the 99th largest library collection in
America, reporting 2,948,999 volumes.
</item 16>

<item 17>
ATA 100
"ATA 100" contains the reference to the ATA numbering system which is a common referencing standard for all commercial aircraft documentation.

 This commonality permits greater ease of learning and understanding for pilots, aircraft maintenance technicians, and engineers alike.

 The standard numbering system was published by the Air Transport Association on June 1, 1956.

 While the ATA 100 numbering system has been superseded, it continued to be widely used until it went out of date back in 2015, especially in documentation for
general aviation aircraft, on aircraft Fault Messages (for Post Flight Troubleshooting and Repair) and the electronic and printed manuals.
</item 17>

<item 18>
British National Bibliography
British National Bibliography (BNB) was established to publish a list of the books, journals and serials that are published in the United Kingdom and Republic
of Ireland.

 It also includes information on forthcoming titles.

 New books and serials have been recorded in the British National Bibliography (BNB) since 1950.

 The British National Bibliography was first established at the British Museum.

 This is the single most comprehensive listing of UK titles.

 UK and Irish publishers are obliged by legal deposit to send a copy of all new publications, including serial titles to BNB for listing.

 The BNB publish the list weekly in electronic form: the last printed weekly list appeared in December 2011.
</item 18>

<item 19>
Minkus catalogue
The Minkus catalogue was a comprehensive catalogue of American and worldwide postage stamps, edited by George A Tlamsa and published by Krause Publications.

 In the United States Minkus competed with the Scott catalogue as a distant second.

 Generally sold through department store stamp collecting departments, it had its own system of numbering stamps which was used in its catalogues and stamp
albums; Scott's numbering system is proprietary.

 The Minkus catalogue and numbering system was acquired by Amos Press in 2004 and no further editions were published.

 The last US catalog was the "2004 Krause-Minkus Standard Catalog of U.S. Stamps".
</item 19>

<item 20>
Broward County Uniform Station Numbering
The Broward County Uniform Station Numbering system is a system by which all fire stations and fire apparatus in Broward County are numbered.

 The numbering system was developed by the Fire Chief's Association of Broward County in order to minimize confusion and create efficient radio communications
at large fires or emergency scenes, where multiple departments were working together.

 The system went into effect on October 1, 1990 after a large fire at GLS Fiberglass in Port Everglades in 1988.

 Prior to 1990, each fire department had its own numbering system, usually starting at 1 and proceeding to number each station that department operated from.

 At this large fire in Port Everglades, Dania Beach Fire Department, Hollywood Fire Department, Port Everglades Public Safety, and Fort Lauderdale Fire
Department all were on scene with their own Engine 1s.

 As a result, every time a person called for "Engine 1" on fireground radios, confusion would ensue.
</item 20>
=== END ITEM id=4adf7acd65cf8926 ===

=== ITEM id=de09e0c576c19e17 ===
Gold sentences and facts:
Sentence 0:  Along with competing in the league, the club will also participate in the FA Cup, EFL Cup and EFL Trophy.
  Fact 0.0: The club will compete in the league.
  Fact 0.1: The club will also participate in the FA Cup.
  Fact 0.2: The club will also participate in the EFL Cup.
  Fact 0.3: The club will also participate in the EFL Trophy.
Sentence 1: The EFL Cup (referred to historically, and colloquially, as simply the League Cup), currently known as the Carabao Cup for sponsorship reasons, is an annual knockout football competition in men's domestic English football.
  Fact 1.0: The EFL Cup is historically referred to as the League Cup.
  Fact 1.1: The EFL Cup is colloquially referred to as simply the League Cup.
  Fact 1.2: The EFL Cup is currently known as the Carabao Cup for sponsorship reasons.
  Fact 1.3: The EFL Cup is an annual knockout football competition.
  Fact 1.4: The EFL Cup is a competition in men's domestic English football.

Retrieved items:
<item 1>
List of Wigan Borough F.C. players
Wigan Borough F.C. was an English football club based in the town of Wigan.

 The club was founded in 1920 and joined the Lancashire Combination.

 In 1921, Borough turned professional when their application was accepted to play in the inaugural season of the newly formed Football League Third Division
North.

 The team played in the Football League for ten seasons, with their most successful season coming in 1928–29, finishing fourth in the league and reaching the
third round of the FA Cup.

 Wigan Borough folded during the 1931–32 season due to financial problems, and League football did not return to the town until Wigan Athletic F.C. were elected
into the Football League in 1978.
</item 1>

<item 2>
2011 Leinster Senior Cup
The 2011 Leinster Senior Cup, was the 110th staging of the Leinster Senior Cup association football competition.

 43 teams entered the 2011 competition including the 11 League of Ireland teams affiliated to the Leinster Football Association who entered the competition at
the Fourth round stage.

 A further 16 Intermediate teams, 14 Junior teams and 2 A Championship sides entered the competition at the First round stage.

 St.Patrick's Athletic won the competition after beating Bohemians 2-0 at Dalymount Park.
</item 2>

<item 3>
2013–14 Real Sociedad season
The 2013–14 season was Real Sociedad's 67th season in La Liga.

 Real Sociedad finished 7th in the league and reached the semifinals of the Copa del Rey.

 The Basque failed to make it out of the group stages of the UEFA Champions League.
</item 3>

<item 4>
2012 Rosenborg BK season
The 2012 season is Rosenborg's 22nd consecutive year in Tippeligaen, and their 45th season in the top flight of Norwegian football.

 It was their second and final season with Jan Jönsson as manager.

 They participated in the Tippeligaen, finishing 3rd.

 They also took part in the 2012 Norwegian Football Cup, getting eliminated by Molde at the Fourth Round stage and the 2012–13 UEFA Europa League, which they
entered at the First qualifying round stage and were eliminated at the group stage.
</item 4>

<item 5>
Springfield Park (Wigan)
Springfield Park was a multi-purpose stadium in Wigan, Greater Manchester.

 It was the home ground of Wigan Athletic F.C. until the club moved to the new JJB Stadium (now DW Stadium) after the 1998–99 season.

 At its largest, the stadium held 40,000.

 In its 102-year existence the ground only saw 32 years as a Football League venue, 11 years for Wigan Borough F.C. and 21 years for Wigan Athletic FC, before
it was demolished to make way for a housing estate in 1999.
</item 5>

<item 6>
1978–79 Wigan Athletic F.C. season
The 1978–79 season was the 41st season in the history of Wigan Athletic F.C. and their first as a professional club in the Football League.

 After finishing 2nd in the Northern Premier League during the previous season, the club was nominated to apply for Football League status, and were elected
into the league to replace Southport.

 After a poor start, the club exceeded expectations in the league, and towards the end of the season, a second consecutive promotion seemed possible.

 The club eventually fell short, finishing the season in 6th place with a total of 55 points.
</item 6>

<item 7>
2017–18 Wigan Athletic F.C. season
The 2017–18 season is Wigan Athletic's 86th year in existence and their first back in League One, after being relegated the previous season.

 Along with competing in the league, the club will also participate in the FA Cup, EFL Cup and EFL Trophy.

 Paul Cook was appointed as manager on 31 May 2017, signing a 3 year deal, following the departure of much of the previous coaching staff the day before.
</item 7>

<item 8>
2006–07 Wigan Athletic F.C. season
The 2006–07 Wigan Athletic F.C. season was the club's 29th season in the Football League and their second season in the Premier League.
</item 8>

<item 9>
2013–14 Midlands football leagues (levels 9–10)
The 2013–14 Midland Football Alliance season was the 20th and final in the history of Midland Football Alliance, a football competition in England.

 The 2013–14 Midland Football Combination season (known as the 2013–14 Athium Midland Football Combination for sponsorship reasons) was the 77th and final in
the history of Midland Football Combination and it was a feeder to the Midland Football Alliance.

 The 2013–14 West Midlands (Regional) League season was the 114th in the history of the West Midlands (Regional) League.

 It was also a feeder league to the Midland Football Alliance.

 At the end of the season the Midland Alliance and the Midland Combination merged to form the Midland Football League.
</item 9>

<item 10>
List of Liverpool F.C. seasons
Liverpool Football Club is an English association football club based in Liverpool, Merseyside.

 The club was formed in 1892 following a disagreement between the board of Everton and club president John Houlding, who owned the club's ground, Anfield.

 The disagreement between the two parties over rent resulted in Everton moving to Goodison Park from Anfield, which left Houlding with an empty stadium.

 Thus, he founded Liverpool F.C. to play in the empty stadium.

 Liverpool won the First Division title for the first time in 1901; since then, the club has won a further seventeen league titles, along with seven FA Cups and
eight Football League Cups.

 They have also been crowned champions of European football on five occasions by winning the European Cup/UEFA Champions League in 1977, 1978, 1981, 1984 and
2005.

 The club was one of 22 members of the Premier League when it was formed in 1992.
</item 10>

<item 11>
EFL Cup
The EFL Cup (referred to historically, and colloquially, as simply the League Cup), currently known as the Carabao Cup for sponsorship reasons, is an annual
knockout football competition in men's domestic English football.

 Organised by the English Football League (EFL), it is open to any club within the top four levels of the English football league system – 92 clubs in total –
comprising the top level Premier League, and the three divisions of the English Football League's own league competition (Championship, League One and League
Two).
</item 11>

<item 12>
List of Liverpool F.C. managers
Liverpool Football Club is an English association football club based in Liverpool, Merseyside.

 The club was formed in 1892 following a disagreement between the board of Everton and club president John Houlding, who owned the club's ground, Anfield.

 The disagreement between the two parties over rent resulted in Everton with is the best moving to Goodison Park from Anfield, which left Houlding with no
tenant.

 Thus, he founded Liverpool F.C. to play in the empty stadium.

 Liverpool won the First Division title for the first time in 1901; since then, the club has won a further 17 league titles, along with seven FA Cups and eight
Football League Cups.

 They have also been crowned champions of European football on five occasions by winning the European Cup/UEFA Champions League in 1977, 1978, 1981, 1984 and
2005.

 The club was one of 22 members of the Premier League when it was formed in 1992.
</item 12>

<item 13>
1979–80 Wigan Athletic F.C. season
The 1979–80 season was the 42nd season in the history of Wigan Athletic F.C. and their second as a professional club in the Football League.
</item 13>

<item 14>
Trinidad and Tobago League Cup
The Trinidad and Tobago League Cup, or commonly known as the First Citizens Cup for sponsorship reasons, is the league cup style football competition open for
Trinidad and Tobago teams competing in the country's TT Pro League.

 Similar to the FA Trophy, it is played on a knockout (single elimination) basis in September and October towards the beginning of each Pro League season.

 Unlike the FA Trophy, where 36 teams enter each season from the top three tiers of the Trinidad and Tobago football league system and the Secondary Schools
Football League, only teams from the TT Pro League compete in the league cup.

 The knockout tournament was inaugurated in 2000 and is currently sponsored by First Citizens Bank.

 Although the league cup is one of the three major domestic trophies attainable by Trinidad and Tobago league teams, it is perceived as a lower priority than
the league championship and the FA Trophy.

 The current theme is "Where Winners Reign", with TT$110,000 to the winner, TT$20,000 to the runners-up, semifinal winners receive TT$7,000, quaterfinal winners
receive TT$5,000 and Play-off round winners receive TT$3,000.
</item 14>

<item 15>
2007–08 Wigan Athletic F.C. season
The 2007–08 Wigan Athletic F.C. season was the club's 30th season in the Football League and their third season in the Premier League.
</item 15>

<item 16>
2017 China Touring Car Championship
The 2017 China Touring Car Championship, also known for sponsorship reasons as the 2017 Sinopec Lubricants China Touring Car Championship, is the ninth season
of the China Touring Car Championship.

 In the Super Cup class, Zhang Zhendong enters the season as defending champion, with Changan Ford Racing Team defending manufacturers' champions.

 In the China Production class, Yang Xi enters the season as defending champion, with Beijing Hyundai Modern Aspect Racing Team defending manufacturers'
champions.
</item 16>

<item 17>
Nick Powell
Nicholas Edward "Nick" Powell (born 23 March 1994) is an English professional footballer who plays for Wigan Athletic as a midfielder.

 He began his career at Crewe Alexandra, initially as a forward, making his debut at the age of 16.

 After impressing for Crewe Alexandra during the 2011–12 season, including scoring in their 2–0 victory in the League Two play-off Final, he moved to Manchester
United in July 2012.

 Unable to break into the Manchester United first team, however, he went on loan to Wigan Athletic, Leicester City and Hull City before being released in June
2016.

 He joined Wigan Athletic in July 2016.

 He has represented England at under-16, under-17, under-18, under-19 and under-21 levels.
</item 17>

<item 18>
List of Liverpool F.C. players (1–24 appearances)
Liverpool Football Club is an English association football club based in Liverpool, Merseyside.

 The club was formed in 1892 following a disagreement between the board of Everton and club president John Houlding, who owned the club's ground, Anfield.

 The disagreement between the two parties over rent resulted in Everton moving to Goodison Park from Anfield, which left Houlding with an empty stadium.

 Thus, he founded Liverpool F.C. to play in the empty stadium.

 Liverpool won the First Division title for the first time in 1901; since then, the club has won a further 17 league titles, along with seven FA Cups and eight
Football League Cups.

 They have also been crowned champions of European football on five occasions by winning the European Cup/UEFA Champions League in 1977, 1978, 1981, 1984 and
2005.

 The club was one of 22 members of the Premier League when it was formed in 1992.

 They experienced the most successful period in their history under the management of Bob Paisley, who guided the team to 21 trophies in nine seasons.
</item 18>

<item 19>
2012–13 Midlands football leagues (levels 9–10)
The 2012–13 Midland Football Alliance season is the 19th in the history of Midland Football Alliance a football competition in England.

 The 2012–13 Midland Football Combination season (known as the 2012–13 Athium Midland Football Combination for sponsorship reasons) is the 76th in the history
of Midland Football Combination a football competition in England and feeder to the Midland Football Alliance.

 The 2012–13 West Midlands (Regional) League season is the 113th in the history of the West Midlands (Regional) League.

 It is also a feeder league to the Midland Football Alliance.
</item 19>

<item 20>
Liverpool F.C. league record by opponent
Liverpool Football Club is an English association football club based in Liverpool, Merseyside, which competes in the top tier of English football, for the
2015–16 season.

 The club was formed in 1892 following a disagreement between the board of Everton and club president John Houlding, who owned the club's ground, Anfield.

 The dispute over rent resulted in Everton leaving Anfield for Goodison Park, which left Houlding with an empty stadium.

 Not content for his ground to lay idle, he created his own club: Liverpool.

 Liverpool joined the Lancashire League on their foundation before the 1892–93 season.

 They ended their inaugural season as league champions, and were elected to The Football League soon afterwards.

 The club remained in The Football League until 1992, when its First Division was superseded as English football's top level by the newly formed Premier League.
</item 20>
=== END ITEM id=de09e0c576c19e17 ===
