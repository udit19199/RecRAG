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

This file has 2 items.

=== ITEM id=62ed4645feaad793 ===
Gold sentences and facts:
Sentence 0: Attorney Fred Gailey (John Payne), Doris's neighbor, takes the young divorcée's daughter Susan (Natalie Wood) to see Santa. Doris has raised her to not believe in fairy tales, but Susan is shaken after seeing Kris speak Dutch with a girl who does not know English. Doris asks Kringle to tell Susan that he is not Santa, but he insists that he is.
  Fact 0.0: Attorney Fred Gailey (John Payne) is Doris's neighbor.
  Fact 0.1: Gailey takes the young divorcée's daughter Susan (Natalie Wood) to see Santa.
  Fact 0.2: Doris has raised Susan to not believe in fairy tales.
  Fact 0.3: Susan is shaken after seeing Kris speak Dutch with a girl who does not know English.
  Fact 0.4: Doris asks Kringle to tell Susan that he is not Santa.
  Fact 0.5: Kringle insists that he is Santa.
Sentence 1: The film stars Rosalind Russell, Jack Hawkins, Richard Beymer, Maximilian Schell, and Annette Gorman, with an early screen appearance from Lana Wood, the sister of Natalie Wood.
  Fact 1.0: The film stars Rosalind Russell, Jack Hawkins, Richard Beymer, Maximilian Schell, and Annette Gorman.
  Fact 1.1: The film includes an early screen appearance from Lana Wood.
  Fact 1.2: Lana Wood is the sister of Natalie Wood.

Retrieved items:
<item 1>
Evelyn Einstein
Evelyn Einstein (28 March 1941 – 13 April 2011) was the adopted daughter of Hans Albert Einstein, the son of Albert Einstein.
</item 1>

<item 2>
Mara Wilson
Mara Elizabeth Wilson (born July 24, 1987) is an American writer and former child actress. She is known for playing Natalie Hillard in Mrs. Doubtfire (1993),
Susan Walker in Miracle on 34th Street (1994), Matilda Wormwood in Matilda (1996) and Lily Stone in Thomas and the Magic Railroad (2000). Since retiring from
film acting, Wilson has focused on writing.
</item 2>

<item 3>
The Night Before Christmas (1933 film)
The Night Before Christmas, also known as Santa's Toys, is a 1933 American Pre-Code animated short film produced by Walt Disney Productions and released by
United Artists. Part of the "Silly Symphony" series, the film is an adaptation of Clement Clarke Moore's poem "A Visit from St. Nicholas", popularly called "The
Night Before Christmas". The film was directed by Disney animator Wilfred Jackson.
</item 3>

<item 4>
The Jacksons: An American Dream
Lawrence Hilton - Jacobs - Joseph Jackson Angela Bassett - Katherine Jackson Holly Robinson Peete - Diana Ross Margaret Avery - Martha Scruse Billy Dee Williams
- Berry Gordy Vanessa Williams - Suzanne de Passe Wylie Draper - Michael Jackson Abolade David Olatunde - Michael Jackson (baby) Alex Burrall - Michael Jackson
(ages 6 -- 8) Jason Weaver - Michael Jackson (ages 9 -- 14) Colin Steele - Jermaine Jackson Jermaine Jackson II - Jermaine Jackson (ages 10 -- 17) Terrence
Howard - Jackie Jackson Bumper Robinson - Jackie Jackson (ages 12 -- 16) Monica Calhoun - Rebbie Jackson Ebonie Smith - La Toya Jackson Kelli Martin - La Toya
Jackson (ages 8 -- 10) Angel Vargas - Tito Jackson Shakiem Jamar Evans - Tito Jackson (ages 11 -- 15) Maya Nicole Johnson - Janet Jackson Monica Allison - Hazel
Gordy Robert Redcross - Randy Jackson Nicolas Phillips - Randy Jackson (age 7 - 9) Marcus Maurice - Marlon Jackson Floyd Myers, Jr.
</item 4>

<item 5>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 5>

<item 6>
Digory Kirke
In the 2005 film The Chronicles of Narnia: The Lion, the Witch and the Wardrobe, he is played as an adult by Jim Broadbent.
</item 6>

<item 7>
The Santa Clause 3: The Escape Clause
The film stars Tim Allen returning as Scott Calvin / Santa Claus and Martin Short as Jack Frost. Allen and Short had previously worked together in the 1997
Disney comedy feature film, Jungle 2 Jungle. Most of the supporting actors from the first two films reprise their roles, with the exception of David Krumholtz,
who played Bernard the Arch - elf. As a result of his absence, Curtis (played by Spencer Breslin), who was previously the Assistant Head Elf, has now been
promoted to Bernard's former position. Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary. This was Peter Boyle's final
film to be released before he died from cancer one month after its release. (The 2008 film All Roads Lead Home would be released posthumously.)
</item 7>

<item 8>
Santa Baby
"Santa Baby" is a 1953 Christmas song written by Joan Javits (the niece of Senator Jacob K. Javits) and Philip Springer, sung originally by Eartha Kitt. The
song is a tongue-in-cheek look at a Christmas list addressed to Santa Claus by a woman who wants extravagant gifts such as sables, yachts, and decorations from
Tiffany's.
</item 8>

<item 9>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 9>

<item 10>
Peyton List (actress, born 1998)
Peyton Roi List (born April 6, 1998) is an American actress and model. She is known for playing Emma Ross on the Disney Channel comedy series Jessie and its
spinoff Bunk'd, and for playing Holly Hills in the Diary of a Wimpy Kid film series. List appeared in various films and television episodes as a young child and
modeled for tween magazines and companies. In 2011, she joined the cast of Jessie as Emma Ross, the eldest of four siblings that are being cared for by a young
nanny. In 2015, she reprised the role in the spinoff series Bunk'd. She starred in the Disney Channel Original Movie The Swap in 2016.
</item 10>

<item 11>
Prodigal Daughters
Prodigal Daughters is a lost 1923 American silent societal drama film produced by Famous Players-Lasky and distributed through Paramount Pictures. The film
stars Gloria Swanson and was directed by Sam Wood. It is based on a novel of the same name by Joseph Hocking.
</item 11>

<item 12>
Scarlett O'Hara
Scarlett O'Hara Scarlett O'Hara as portrayed by Vivien Leigh in the 1939 film adaptation of Gone with the Wind First appearance Gone with the Wind Created by
Margaret Mitchell Portrayed by Vivien Leigh (Gone with the Wind) Joanne Whalley (Scarlett) Information Full name Katie Scarlett O'Hara Gender Female Family
Gerald O'Hara (father, deceased) Ellen Robillard O'Hara (mother, deceased) Susan Elinor ``Suellen ''O'Hara Benteen (sister) Caroline Irene`` Carreen'' O'Hara
(sister) Gerald O'Hara Jr. (name of 3 brothers, all deceased) Spouse (s) Charles Hamilton (1st; deceased) Frank Kennedy (2nd; deceased) Rhett Butler (3rd)
Children Wade Hampton Hamilton (son with Charles) Ella Lorena Kennedy (daughter with Frank) Eugenie Victoria ``Bonnie Blue ''Butler (daughter with Rhett;
deceased) Katie Colum`` Cat'' Butler (daughter with Rhett in Scarlett) Relatives Langston Butler (father - in - law named in Scarlett;
</item 12>

<item 13>
Miracle on 34th Street
Miracle on 34th Street (originally released in the United Kingdom as The Big Heart) is a 1947 American Christmas comedy - drama film written and directed by
George Seaton and based on a story by Valentine Davies. It stars Maureen O'Hara, John Payne, Natalie Wood and Edmund Gwenn. The story takes place between
Thanksgiving Day and Christmas Day in New York City, and focuses on the impact of a department store Santa Claus who claims to be the real Santa. The film has
become a perennial Christmas favorite.
</item 13>

<item 14>
Five Finger Exercise
The film stars Rosalind Russell, Jack Hawkins, Richard Beymer, Maximilian Schell, and Annette Gorman, with an early screen appearance from Lana Wood, the sister
of Natalie Wood.
</item 14>

<item 15>
The Sound of Music
The entire children's cast was nominated for Best Featured Actress category as a single nominee, even though two of the children were boys.
</item 15>

<item 16>
Susan Banks
Susan Banks is a fictional character on NBC's daytime drama Days of Our Lives. She was played by Eileen Davidson from November 4, 1996 to April 8, 1998, and
again in 2014 and 2017. Susan is the eccentric mother of Elvis ``EJ ''DiMera, and once acted as Kristen Blake's doppelganger. In November 2011, it was announced
that Brynn Thayer would take over the role of Susan, since Davidson was committed to The Young and the Restless. Thayer made her brief one - off appearance as
Susan on December 7, 2011.
</item 16>

<item 17>
The Cleveland Show
Reagan Gomez - Preston plays Roberta Tubbs, the stepdaughter of Cleveland. Gomez has stated that she uses her own voice to portray Roberta, and that she herself
gets mistaken for a fifteen - year - old over the phone ``all the time. ''Before Gomez was cast as Roberta, Nia Long (who co-starred with Lathan in The Best Man
franchise) provided the character's voice during the first thirteen episodes. According to Long, she was replaced because producers decided they wanted an
actress with a younger - sounding voice, given that the character is a teenager.
</item 17>

<item 18>
The Parent Trap (1961 film)
The Parent Trap is a 1961 Walt Disney Technicolor film. It stars Hayley Mills (in a dual role), Maureen O'Hara and Brian Keith in a story about teenage twins on
a quest to reunite their divorced parents. The screenplay by the film's director David Swift was based upon the 1949 book Lottie and Lisa (German: Das Doppelte
Lottchen) by Erich Kästner. The Parent Trap was nominated for two Academy Awards, was broadcast on television, saw three television sequels, was remade in 1998
with Lindsay Lohan, and has been released on digital stereo LaserDisc format in 1986 as well as VHS and DVD in 2000. The original film was Mills' second of six
films for Disney.
</item 18>

<item 19>
The Family Stone
The plot follows the Christmas holiday misadventures of the Stone family in a small New England town when the eldest son, played by Mulroney, brings his uptight
girlfriend (played by Parker) home with the intention of proposing to her with a cherished heirloom ring. Overwhelmed by the hostile reception, she begs her
sister to join her for emotional support, triggering further complications.
</item 19>

<item 20>
Nanny McPhee and the Big Bang
Maggie Smith as Agatha Rose Doherty (née Brown), the owner of the shop at which Mrs. Green works. She is baby Aggie from the first film grown up.
</item 20>

<item 21>
Mishael Morgan
Marie - Charms Mishael Morgan (born July 15, 1986) known professionally as Mishael Morgan, is a Trinidadian - Canadian actress known for the role of Hilary
Curtis on CBS Daytime soap opera, The Young and the Restless.
</item 21>

<item 22>
Peggy Olson
At the end of Season 1, which takes place just before Thanksgiving 1960, Peggy is promoted to Junior Copywriter, heading up the new Clearasil account. Just
after receiving the promotion, Peggy begins experiencing severe abdominal pain; she attributes it to a ``bad sandwich ''from the office cart and heads to St.
Mary's Hospital in Brooklyn. She is shocked and in denial when informed she's actually in labor. As she gets up to leave, she collapses, and the hospital staff
moves her into a hospital room in labor and delivery. She gives birth to a healthy baby boy, whom she refuses to hold or look at.
</item 22>

<item 23>
Secret of the Wings
Mae Whitman as Tinker Bell, a tinker fairy and Periwinkle's twin sister. Lucy Hale as Periwinkle, a frost fairy and Tinker Bell's twin sister. Timothy Dalton as
Lord Milori, the lord of the Winter Woods and Queen Clarion's love interest. Jeff Bennett as Dewey, a frost fairy. Lucy Liu as Silvermist, a water fairy. Raven
- Symone as Iridessa, a light fairy. Megan Hilty as Rosetta, a garden fairy. Pamela Adlon as Vidia, a fast - flying fairy. Angela Bartys as Fawn, an animal
fairy. Matt Lanter as Sled, a frost fairy and Rosetta's love interest. Debby Ryan as Spike, a frost fairy and Periwinkle's best friend. Grey DeLisle as Gliss, a
frost fairy and Periwinkle's secondary best friend. Rob Paulsen as Bobble, a wispy tinker fairy with large glasses and Clank's best friend. Jeff Bennett as
Clank, a large tinker fairy.
</item 23>

<item 24>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 24>

<item 25>
Audrey Rose (novel)
Audrey Rose is a novel written by Frank De Felitta, published in 1975. about a couple confronted with the idea that their young daughter might be the
reincarnation of another man's child. The book was inspired by an incident in which De Felitta's young son began displaying unusual talents and interests,
leading an occultist to suggest to De Felitta that the child might be remembering a previous life. The book was followed by a 1982 sequel, "For Love of Audrey
Rose".
</item 25>

<item 26>
Annie Esmond
Esmond was born in Surrey, England. She made her stage debut in pantomime in Sheffield in 1891 and later appeared on the American as well as British stage for
many years before going into silent films and later talkies. She became a prolific supporting actress in films, often playing servants and nannies, as in "Dear
Octopus" (1943).
</item 26>

<item 27>
Father of Four in the Snow
Father of Four in the Snow () is a 1954 Danish family film directed by Alice O'Fredericks and starring Ib Schønberg. It was produced under the ASA Film banner.
</item 27>

<item 28>
The Princess Diaries (film)
The Princess Diaries is a 2001 American teen romantic comedy film directed by Garry Marshall and written by Gina Wendkos, based on Meg Cabot's 2000 novel of the
same name. It stars Anne Hathaway (in her film debut) as Mia Thermopolis, a teenager who discovers that she is the heir to the throne of the fictional Kingdom
of Genovia, ruled by her grandmother Queen dowager Clarisse Renaldi (Julie Andrews). The film also stars Heather Matarazzo, Héctor Elizondo, Mandy Moore, and
Robert Schwartzman.
</item 28>

<item 29>
List of Back to the Future characters
Marty (Jr.) and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 29>

<item 30>
Madison James
Madison James Days of our Lives character Portrayed by Sarah Joy Brown Duration 2011 -- 12 First appearance October 4, 2011 (2011 - 10 - 04) Last appearance
August 15, 2012 (2012 - 08 - 15) Created by Marlene Clark Poulter and Darrell Ray Thomas, Jr. Introduced by Ken Corday, Noel Maxam and Greg Meng Classification
Former, regular Profile Other names Madison McEntyre Occupation CEO of Mad World Cosmetics Residence Deceased show Family Siblings Becky (sister) Spouse Ian
McAllister
</item 30>

<item 31>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 31>

<item 32>
List of Back to the Future characters
Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 32>

<item 33>
Invisible Child
Invisible Child is a 1999 American television drama film starring Rita Wilson as a mother who imagines she has three children when she has only two. Fearing his
wife may be institutionalized because of her delusional disorder, her husband goes along with this charade as though it is perfectly normal. The 10-year-old
daughter assists her father in facilitating the delusion. The youngest child seems to really believe that he has a sister named "Maggie." They hire a nanny who
initially goes along with the family's unusual situation, but she becomes concerned about the effects on the real children and reports the family to child
protective services.
</item 33>

<item 34>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 34>

<item 35>
Charlie's Angels
Actor Character Seasons Years 5 Kate Jackson Sabrina Duncan Main 1976 -- 1979 Farrah Fawcett Jill Munroe Main Guest 1976 -- 1977 Jaclyn Smith Kelly Garrett Main
1976 -- 1981 Cheryl Ladd Kris Munroe Main 1977 -- 1981 Shelley Hack Tiffany Welles Main 1979 -- 1980 Tanya Roberts Julie Rogers Main 1980 -- 1981 David Doyle
John Bosley Main 1976 -- 1981 John Forsythe (voice) Charles ``Charlie ''Townsend Main 1976 -- 1981
</item 35>

<item 36>
Pretty in Pink
Molly Ringwald as Andie Walsh Harry Dean Stanton as Jack Walsh Jon Cryer as Philip F. ``Duckie ''Dale Annie Potts as Iona James Spader as Steff McKee Andrew
McCarthy as Blane McDonough Kate Vernon as Benny Hanson Andrew Dice Clay as Bouncer Kristy Swanson as Duckette Alexa Kenin as Jena Hoeman Dweezil Zappa as Simon
Gina Gershon as Trombley
</item 36>

<item 37>
Adriana Caselotti
Adriana Caselotti Caselotti in 1937 (1916 - 05 - 06) May 6, 1916 Bridgeport, Connecticut, U.S. January 18, 1997 (1997 - 01 - 18) (aged 80) Los Angeles,
California, U.S. Cause of death Respiratory failure from lung cancer Resting place Ashes scattered at Newport Beach, California Nationality American Occupation
Actress, voice actress, singer Years active 1932 -- 1997 Notable work Original voice of Princess Snow White in Disney's Snow White and the Seven Dwarfs (1937)
Spouse (s) Robert Chard (m. 1945 --?; divorced) Norval Mitchell (m. 1952; his death 1972) Dr. Joseph Dana Costigan (m. 1972; his death 1982) Florian St. Pierre
(m. 1989 --?; divorced) Parent (s) Guido Caselotti (father) Maria Orefice (mother) Relatives Louise Caselotti (older sister) Awards Disney Legend (1994)
</item 37>

<item 38>
Danica McKellar
Danica Mae McKellar (born January 3, 1975) is an American actress, voice actress, mathematics writer, and education advocate. She played Kevin Arnold's on - off
girlfriend Winnie Cooper in the television series The Wonder Years.
</item 38>

<item 39>
The Miracle Child
The Miracle Child (French: L'enfant du miracle) is a 1932 French science fiction film based on a play of the same name by Robert Charvay and Paul Gavault. The
plot of the film centers around a widow named Blanche Montel who endeavours to find a man with whom to produce a child so that she can pretend that the child
was her late husband's and so inherit a fortune. In a scene which has been cited as particularly humorous, a few characters interrupt a Spiritualist séance and
are subsequently believed to be ghosts. Ginette Leclerc's minor role in "The Miracle Child" was one of her first acting roles in a long and successful career.
</item 39>

<item 40>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 40>

<item 41>
Marnie (film)
Margaret ``Marnie ''Edgar (Tippi Hedren) steals $10,000 from her employer's company safe and flees. She had used her charms on Sidney Strutt (Martin Gabel), a
tax consultant, to get a clerical job without references. After changing her appearance and identity, she makes a quick trip to a horse stable in Virginia,
where she keeps a horse named Forio, and then to Baltimore for a surprise visit to her mother, Bernice (Louise Latham). Though Bernice seems to care more for a
young neighbor named Jessie than she does for her own daughter, Marnie gives her money.
</item 41>

<item 42>
Lilian Turner
Lilian Turner (21 August 1867 – 25 August 1956), born Lilian Wattnall Burwell, was the elder sister of Ethel Turner and the daughter of Bennett George and Sarah
Jane Burwell. Bennett George Burwell died when Lilian was still a young child, and her mother married a widower, Henry Turner, a year later. Both Lilian and
Ethel would later take their step-father's name for their professional writing careers. Sarah and Henry had a daughter, Jeannie Rose (born 1873), but Henry died
suddenly in 1878. The following year, Sarah took her three daughters to Australia, where she met and married Charles Cope in Sydney.
</item 42>

<item 43>
Elizabeth II
Elizabeth's only sibling, Princess Margaret, was born in 1930. The two princesses were educated at home under the supervision of their mother and their
governess, Marion Crawford. Lessons concentrated on history, language, literature and music. Crawford published a biography of Elizabeth and Margaret's
childhood years entitled The Little Princesses in 1950, much to the dismay of the royal family. The book describes Elizabeth's love of horses and dogs, her
orderliness, and her attitude of responsibility. Others echoed such observations: Winston Churchill described Elizabeth when she was two as "a character. She
has an air of authority and reflectiveness astonishing in an infant." Her cousin Margaret Rhodes described her as "a jolly little girl, but fundamentally
sensible and well-behaved".
</item 43>

<item 44>
List of Little House on the Prairie characters
Name Seasons No. of episodes Portrayer Character summary Almanzo Wilder 6 -- 9 65 Dean Butler Farmer; Laura's husband (season 7); Rose's father; Nicknamed
``Manly ''by Laura Adam Kendall 4 -- 8 35 Linwood Boomer Teacher of the blind; Mary's husband (season 5) Adam Kendall Jr. 6 Unknown Adam and Mary's son; dies in
fire with Alice Garvey Jenny Wilder 9 18 Shannen Doherty Almanzo's niece, whom he gets custody of after his brother / her father Royal dies Rose Wilder 8 -- 9
17 Jennifer and Michele Steffin Almanzo and Laura's daughter Eliza Jane Wilder 6 -- 8 14 Lucy Lee Flippin Teacher; Almanzo's older sister
</item 44>

<item 45>
Cammie King
Eleanore Cammack ``Cammie ''King (August 5, 1934 -- September 1, 2010) was an American child actress. She is best known for her portrayal of`` Bonnie Blue
Butler'' in Gone with the Wind (1939). She also provided the voice for the doe ``Faline ''as a fawn in the animated Disney film, Bambi (1942).
</item 45>

<item 46>
The Secret Sin
The Secret Sin is a surviving 1915 silent film drama produced by Jesse Lasky and distributed by Paramount Pictures. It was directed by Frank Reicher and starred
Blanche Sweet, Thomas Meighan and Sessue Hayakawa. This film often thought lost actually survives at the Library of Congress and along with a few other
surviving Lasky features from 1915-17 allows viewing of Blanche Sweet during her Paramount period immediately after she left D. W. Griffiths employ. In this
film Sweet has a rare chance to act in a double exposure scene playing two different characters.
</item 46>

<item 47>
Miracle on 34th Street
Kris Kringle (Edmund Gwenn) is indignant to find that the man assigned to play Santa in the annual Macy's Thanksgiving Day Parade (Percy Helton) is intoxicated.
When he complains to event director Doris Walker (Maureen O'Hara), she persuades Kris to take his place. He does so well, he is hired to play Santa at Macy's
flagship New York City store on 34th Street.
</item 47>

<item 48>
Imitation of Life (1959 film)
The cast also features Sandra Dee, Dan O'Herlihy, Susan Kohner, Robert Alda and Juanita Moore as Annie Johnson. Kohner and Moore received Academy Award
nominations for their performances. Gospel music star Mahalia Jackson appears as a church choir soloist.
</item 48>

<item 49>
Casper (film)
Christina Ricci as Kathleen ``Kat ''Harvey, Dr. James Harvey's 13 - year - old daughter and Casper's love interest, who has lost her mother and wants to make a
friend.
</item 49>

<item 50>
Claudia Wells
Claudia Grace Wells (born July 5, 1966) is an American actress best known for her role as Jennifer Parker in the film Back to the Future (1985).
</item 50>

<item 51>
Little Miss Sunshine
Little Miss Sunshine is a 2006 American comedy-drama road film and the directorial debut of the husband-wife team of Jonathan Dayton and Valerie Faris. The
screenplay was written by first-time writer Michael Arndt. The film stars Greg Kinnear, Steve Carell, Toni Collette, Paul Dano, Abigail Breslin, and Alan Arkin,
and was produced by Big Beach Films on a budget of US$8 million. Filming began on June 6, 2005 and took place over 30 days in Arizona and Southern California.
</item 51>

<item 52>
Linda Evans
Linda Evans (born Linda Evenstad on November 18, 1942), is an American actress known primarily for her roles on television. In the 1960s, she gained notice for
playing Audra Barkley, the daughter of Victoria Barkley (played by Barbara Stanwyck) in the Western television series, The Big Valley (1965 -- 1969). However,
she is most prominently known for the role of Krystle Carrington, the devoted wife of Blake Carrington (played by John Forsythe) in the 1980s ABC prime time
soap opera Dynasty, a role she played from 1981 to 1989.
</item 52>

<item 53>
Lucy Kennedy
Kennedy grew up in Sandycove, Dublin, the middle child of three girls. Her father is John Kennedy who would later feature alongside his daughter as her pianist
on "The Lucy Kennedy Show".
</item 53>

<item 54>
Freaky Friday (2003 film)
Anna Coleman is an average teenager with a stressful life due to her stodgy widowed mother, Tess, and annoying younger brother, Harry. The conflicts revolve
around: Tess's upcoming second marriage to Ryan, which Anna is not emotionally ready for due to her father's death three years before; Anna's pop rock band -
Pink Slip - which Tess hates because according to Anna, she thinks that they are all noise; Anna's claims about her archrival, Stacey Hinkhouse, who does n't
stop tormenting her and has Tess convinced that she and Anna are still best friends like they used to be; and her sadistic English teacher, Mr. Elton Bates, who
gives her an ``F ''on everything she does no matter how hard she tries. Tess also disapproves of Anna's crush, Jake, an older student. To make matters worse,
Anna gets detention twice during the school day. One for backtalking to Mr. Bates in the hallway, and another for hitting Stacey in the back with a volleyball
on purpose during physical education after Stacey did it multiple times to her on purpose and got away scot free.
</item 54>

<item 55>
Marni Nixon
In 1962, she also sang Wood's high notes in Gypsy. For My Fair Lady in 1964, she again worked with the female lead of the film, Audrey Hepburn, to perform the
songs of Hepburn's character Eliza. Because of her uncredited dubbing work in these films, Time magazine called her`` The Ghostess with the Mostest''.
</item 55>

<item 56>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 56>

<item 57>
Mickey Kuhn
Theodore Matthew Michael Kuhn, Jr. (born September 21, 1932), known as Mickey Kuhn, is an American former child actor of the 1930s, 1940s and 1950s. He came to
prominence in 1939 playing Beau Wilkes in Gone with the Wind.
</item 57>

<item 58>
Children of the Street
Children of the Street (German: Kinder der Straße) is a 1929 German silent film directed by Carl Boese and starring Lissy Arna, Heinrich George and Rudolf
Biebrach.
</item 58>

<item 59>
Practical Magic
Caralyn Kozlowski as Regina, Sally and Gillian's mother, who died of a broken heart after losing her husband to the Owens' curse.
</item 59>

<item 60>
A Very Brady Christmas
A Very Brady Christmas is a 1988 American made - for - television comedy - drama film starring the original cast members of the 1969 -- 1974 sitcom The Brady
Bunch, with the exception of Susan Olsen, who was on her honeymoon at the time of filming and was replaced by Jennifer Runyon in the role of Cindy. Ron Kuhlman
and Jerry Houser both reprised their characters from the short - lived 1981 sitcom The Brady Brides.
</item 60>

<item 61>
Laura Hope Crews
Laura Hope Crews (December 12, 1879 -- November 12, 1942) was a leading actress of the American stage in the first decades of the 20th century who is best
remembered today for her later work as a character actress in motion pictures of the 1930s. Her best - known film role was Aunt Pittypat in Gone with the Wind.
</item 61>

<item 62>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 62>

<item 63>
4 Little Girls
4 Little Girls is a 1997 American historical documentary film about the 15 September 1963 case of four African-American girls (Addie May Collins, Carol Denise
McNair, Cynthia Wesley, Carole Rosamond Robertson) in the 16th Street Baptist Church bombing in Birmingham, Alabama. It was directed by Spike Lee and nominated
for an Academy Award for Best Documentary.
</item 63>

<item 64>
Between Miracles
Between Miracles () is a 1971 Italian commedia all'italiana film written and directed by Italian actor Nino Manfredi, in his debut as feature film director.
</item 64>

<item 65>
Connie Clausen
Connie Clausen (born Constance Clausen on June 11, 1923, in Menasha, Wisconsin, and died September 7, 1997, in New York City) was an actress, author, and
literary agent.
</item 65>

<item 66>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 66>

<item 67>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 67>

<item 68>
Grown Ups (film)
His wife Deanne (Maya Rudolph), the primary breadwinner of the family, is pregnant with another child and shares the house with her mother (Ebony Jo - Ann). Rob
(Rob Schneider), nicknamed Carrot, has been divorced three times and holds custody of his daughters Jasmine, Amber, and Bridget (Madison Riley, Jamie Chung, and
Ashley Loren). His current wife, Gloria (Joyce Van Patten), is 30 years older than him. Marcus (David Spade) is a slacker and lothario. All five friends
regularly harass each other in comedic fashion throughout the film: Lenny for being rich, Eric for being overweight, Kurt for being skinny and useless, Rob for
his continuous use of the joke`` Maize!'' and for having a much older wife, and Marcus for being sexually juvenile.
</item 68>

<item 69>
Christel Khalil
Christel Khalil Christel Adnana Mina Khalil (1987 - 11 - 30) November 30, 1987 (age 30) Los Angeles, California Occupation Actress Years active 1993 -- present
Known for The Young and the Restless as Lily Winters (2002 -- present) Spouse (s) Stephen Hensley (m. 2008 -- 2011) Children
</item 69>

<item 70>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 70>

<item 71>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 71>

<item 72>
Anna (Frozen)
Princess Anna of Arendelle is a fictional character who appears in Walt Disney Animation Studios' 53rd animated film Frozen. She is voiced by Kristen Bell as an
adult. At the beginning of the film, Livvy Stubenrauch and Katie Lopez provided her speaking and singing voice as a young child, respectively. Agatha Lee Monn
portrayed her as a nine - year - old (singing).
</item 72>

<item 73>
Freaky Friday (2003 film)
Freaky Friday is a 2003 American fantasy comedy film directed by Mark Waters and written by Heather Hach and Leslie Dixon, based on the novel of the same name
by Mary Rodgers. It stars Jamie Lee Curtis and Lindsay Lohan as a mother and daughter whose bodies are switched due to a mysterious and magical fortune cookie.
</item 73>

<item 74>
Daniel Stern (actor)
Daniel Jacob Stern (born August 28, 1957) is an American film and television actor, director and screenwriter. He is known for his roles as Marv Merchants in
Home Alone, Home Alone 2: Lost in New York, and the voice of Adult Kevin Arnold on the television series The Wonder Years. He also starred in the horror comedy
film Otis.
</item 74>

<item 75>
Dennis the Menace (film)
Mason Gamble as Dennis Mitchell, a mischievous 5 - year - old boy Walter Matthau as George Wilson, a neighbor and Martha's husband Joan Plowright as Martha
Wilson, George's wife Christopher Lloyd as Switchblade Sam, a burglar Robert Stanton as Henry Mitchell, Alice's husband and Dennis' father Lea Thompson as Alice
Mitchell, Henry's wife and Dennis' mother Amy Sakasitz as Margaret Wade, Dennis' friend Kellen Hathaway as Joey McDonald, Dennis' friend Paul Winfield as Chief
of Police Ben Stein as Boss (only as a cameo shot at a meeting) Natasha Lyonne as Polly Devin Ratray as Mickey Hank Johnston as Gunther Beckman Melinda Mullins
as Andrea Billie Bird as Edith Butterwell Bill Erwin as Edward Little Arnold Stang as the Photographer Jeannie Russell as Neighbor
</item 75>

<item 76>
Where the Heart Is (2000 film)
After... 17 - year - old and seven months pregnant Novalee Nation (Natalie Portman) is abandoned by boyfriend Willy Jack Pickens (Dylan Bruno) at the local
Walmart in Sequoyah when she uses the restroom and buys new shoes, she meets Thelma ``Sister ''Husband (Stockard Channing) who presents her with a buckeye tree,
and Moses Whitecotton (Keith David), a local photographer who advises her to give her baby a strong name. A sickly and homeless Novalee is forced to live in the
Walmart, undetected. Novalee is also acquainted with surly librarian Forney Hull (James Frain) who looks after his alcoholic sister Mary Elizabeth (Margaret
Hoard). During a thunderstorm Novalee, alone at Walmart, goes into labor. Forney, who is now in awe of Novalee, smashes through the Walmart window to help
deliver her child whom she names Americus. Novalee instantly becomes a media darling, and in hospital is befriended by Nurse Lexie Coop (Ashley Judd).
</item 76>

<item 77>
Sarah McLeod
Sarah McLeod (born 18 July 1971) is a New Zealand film and television actress. Her most notable role was in the Peter Jackson films The Lord of the Rings: The
Fellowship of the Ring and The Lord of the Rings: The Return of the King as Rosie Cotton, a female hobbit who marries Samwise Gamgee. Her daughter Maisy played
Rosie and Sam's baby. McLeod also co-starred in the New Zealand soap opera Shortland Street as Cindy Watson from 2008 to 2009.
</item 77>

<item 78>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 78>

<item 79>
Dirty Dancing
"Dirty Dancing" is based in large part on screenwriter Eleanor Bergstein's own childhood: she is the younger daughter of a Jewish doctor from New York and had
spent summers with her family in the Catskills where she participated in "Dirty Dancing" competitions; she was also nicknamed "Baby" herself as a girl. In 1980,
Bergstein wrote a screenplay for the Michael Douglas film, "It's My Turn", however the producers cut an erotic dancing scene from the script, prompting her to
conceive a new story that took inspiration from her youth dance competitions. In 1984, she pitched the idea to MGM executive Eileen Miselle, who liked it and
teamed Bergstein with producer Linda Gottlieb. They set the film in 1963, with the character of Baby based on Bergstein's own life and the character of Johnny
based on the stories of Michael Terrace, a dance instructor whom Bergstein met in the Catskills in 1985 while she was researching the story. She finished the
script in November 1985, but management changes at MGM put the script into turnaround, or limbo.
</item 79>

<item 80>
Susan Banks
Susan Banks is a fictional character on NBC's daytime drama Days of Our Lives. She was played by Eileen Davidson from November 4, 1996 to April 8, 1998, and
again in 2014 and 2017. Susan is the mother of Elvis ``EJ ''DiMera, and once acted as Kristen Blake's doppelganger. In November 2011, it was announced that
Brynn Thayer would take over the role of Susan, since Davidson was committed to The Young and the Restless. Thayer made her appearance on December 7, 2011.
</item 80>

<item 81>
Lilla Crawford
Lilla Crawford (born March 28, 2001) is an American actress best known for portraying the title role in the 2012 Broadway revival of Annie. She made her feature
- film debut playing Little Red Riding Hood in the 2014 Disney film Into the Woods. Since 2017, Crawford has voiced the leading character in the Nickelodeon
series Sunny Day.
</item 81>

<item 82>
Miracle on 34th Street
Attorney Fred Gailey (John Payne), Doris's neighbor, takes the young divorcée's daughter Susan (Natalie Wood) to see Santa. Doris has raised her to not believe
in fairy tales, but Susan is shaken after seeing Kris speak Dutch with a girl who does not know English. Doris asks Kringle to tell Susan that he is not Santa,
but he insists that he is.
</item 82>

<item 83>
Valley Girls
``Valley Girls ''provides insight on the mysterious past of character Lily van der Woodsen (played by Kelly Rutherford as an adult and Brittany Snow as a
teenager) through a series of flashbacks to her life as a teenager in the 1980s. In the past, Lily runs away from her wealthy parents to live in the San
Fernando Valley with her sister Carol Rhodes (Krysten Ritter), the black sheep of the family. In the present, Lily's daughter Serena van der Woodsen (Blake
Lively) rebels against her mother while her classmates prepare for the Prom. The episode introduces the main cast of Valley Girls as guest actors.
</item 83>

<item 84>
Miracle on 34th Street
Maureen O'Hara as Doris Walker John Payne as Frederick M. ``Fred ''Gailey Edmund Gwenn as Kris Kringle Gene Lockhart as The Hon. Henry X. Harper Natalie Wood as
Susan Walker Porter Hall as Granville Sawyer William Frawley as Charlie Halloran Jerome Cowan as District Attorney Thomas Mara Philip Tonge as Julian
Shellhammer
</item 84>

<item 85>
Eleanor Greatorex
Eleanor Greatorex was born in 1854 in New York City. Her mother was Eliza Pratt Greatorex and her sister, Kathleen Greatorex.
</item 85>

<item 86>
List of actors nominated for two Academy Awards in the same year
Year (Ceremony) Actor / Actress Category Film title used in nomination Result 1938 (11th) Fay Bainter Best Actress White Banners Nominated Best Supporting
Actress Jezebel Academy Award! Won 1942 (15th) Teresa Wright Best Actress The Pride of the Yankees Nominated Best Supporting Actress Mrs. Miniver Academy Award!
Won 1944 (17th) Barry Fitzgerald Best Actor Going My Way Nominated Best Supporting Actor Academy Award! Won 1982 (55th) Jessica Lange Best Actress Frances
Nominated Best Supporting Actress Tootsie Academy Award! Won 1988 (61st) Sigourney Weaver Best Actress Gorillas in the Mist Nominated Best Supporting Actress
Working Girl Nominated 1992 (65th) Al Pacino Best Actor Scent of a Woman Academy Award! Won Best Supporting Actor Glengarry Glen Ross Nominated 1993 (66th)
Holly Hunter Best Actress The Piano Academy Award!
</item 86>

<item 87>
Miracle on 34th Street
Miracle on 34th Street Theatrical release poster Directed by George Seaton Produced by William Perlberg Screenplay by George Seaton Story by Valentine Davies
Starring Maureen O'Hara John Payne Natalie Wood Edmund Gwenn Music by Cyril J. Mockridge Cinematography Lloyd Ahern Charles G. Clarke Edited by Robert L.
Simpson Production company 20th Century Fox Distributed by 20th Century Fox Release date June 4, 1947 (1947 - 06 - 04) Running time 96 minutes Country United
States Language English Budget $630,000 Box office $2.7 million (US rentals)
</item 87>

<item 88>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 88>

<item 89>
Miracle on 34th Street
Jack Albertson as Post Office Mail Sorter Harry Antrim as R.H. Macy Lela Bliss as Mrs. Shellhammer Jeff Corey as Reporter Mary Field as Dutch Girl's Adopted
Mother William Forrest as Dr. Rogers at Bellevue Alvin Greenman as Alfred Theresa Harris as Cleo, the Walkers' maid / housekeeper Percy Helton as Drunken Santa
Claus Herbert Heyes as Mr. Gimbel Robert Karnes as 2nd Bellevue Intern Snub Pollard as Mail - Bearing Court Officer Thelma Ritter as Peter's Mother James Seay
as Dr. Pierce, physician at the Brooks Memorial Home for the Aged
</item 89>

<item 90>
Marni Nixon
In 1956, she worked closely with Deborah Kerr to supply the star's singing voice for the film version of Rodgers and Hammerstein's The King and I and the next
year she again worked with Kerr to dub her voice in An Affair to Remember. That year, she also sang for Sophia Loren in Boy on a Dolphin. In 1960, she dubbed
Janet Leigh's voice in Pepe and had an on - screen chorus role in Can - Can. In 1961's West Side Story, the studio kept her work on the film (as the singing
voice of Natalie Wood's Maria) a secret from the actress, and Nixon also dubbed Rita Moreno's singing in the film's ``Tonight ''quintet. She asked the film's
producers for, but did not receive, any direct royalties from her work on the film, but Leonard Bernstein contractually gave her 1 / 4 of one percent of his
personal royalties from it. In 1962, she also sang Wood's high notes in Gypsy.
</item 90>

<item 91>
Alyvia Alyn Lind
Alyvia Alyn Lind is an American child actress. She is best known for roles of Faith Newman on the CBS daytime soap opera The Young and the Restless since 2011,
and young 9 - year - old Dolly Parton in the made - for - television movies Dolly Parton's Coat of Many Colors and Christmas of Many Colors: Circle of Love.
</item 91>

<item 92>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 92>

<item 93>
Santa Claus Is Comin' to Town (film)
Santa Claus Is Comin 'to Town is a 1970 Christmas stop motion animated television special produced by Rankin / Bass Productions. The film stars Fred Astaire as
the narrator S.D. Kluger, Mickey Rooney as Kris Kringle / Santa Claus, Keenan Wynn as the Winter Warlock, and Paul Frees in various roles. The film tells the
story of how Santa Claus and several Claus - related Christmas traditions came to be. It is based on the hit Christmas song Santa Claus Is Comin' to Town, which
was introduced on radio by Eddie Cantor in 1934, and the story of Saint Nicholas.
</item 93>

<item 94>
Marla Adams
Marla Adams (born August 28, 1938; Ocean City, New Jersey) is an American television actress, best known for her roles as Belle Clemens on The Secret Storm,
from 1968 to 1974, and as Dina Abbott Mergeron on The Young and the Restless. As Belle Clemens, she was the show's reigning villainess for the last years of its
run, stopping at almost nothing to destroy the life of the show's leading heroine, Amy Ames. Like Vicky and Dorian later on One Life to Live, the two rivals
were at one time related through marriage. As Dina Abbott on The Young and the Restless from 1983 to 1986, in 1991 and again in 1996, she caused major
disruptions in the lives of her three children and ex-husband John Abbott and his wife Jill. She reprised her role as Dina for three episodes on The Young and
the Restless in 2008 when Katharine Chancellor was presumed dead. In May 2017, Adams returned to The Young and the Restless. The following March, Adams'
performance garnered her an Emmy Nomination for Best Supporting Actress.
</item 94>

<item 95>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 95>

<item 96>
Linda Cardellini
Linda Edna Cardellini (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and Geeks, Samantha Taggart on ER, Velma
Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series Mad Men, Meg Rayburn on the Netflix
original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for voicing roles in animated projects
such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity Falls, and Megan in Sanjay and
Craig.
</item 96>

<item 97>
McLeod's Daughters (season 5)
In the fifth season finale, Tess has a recurring dream about Nick. Meanwhile, Stevie tries to put off her feelings about Alex, but ca n't do it anymore, so she
goes to lay it on the line. Alex and Sandra, however, suffer from Harry's dismissal of them and the moving on Nick, and the two end up in the shack Harry wants
renovated to lure Sally back. The shack catches on fire and Stevie is there to save them, but the timing for Alex is n't right for Stevie to tell him her
feelings. And, Jodi gets the DNA results back - she is Jack McLeod's daughter, but when she goes to tell Tess, Tess is sleeping. The two do not notice that
Nick's watch has started to tick again.
</item 97>

<item 98>
Where the Heart Is (2000 film)
Her estranged mother Mama Lil (Sally Field), visits after seeing her daughter on television, and disappears with the money donated by well - wishers. Sister
Husband arrives and offers to take in Novalee and Americus. Three years later, Novalee becomes a photographer with the help of Moses. When a tornado blows
through Sequoyah, Sister Husband is killed. In her memory, Novalee shoots a picture of Americus and the still - standing buckeye tree amidst the damage from the
storm. After the funeral, Novalee finds out that she is the beneficiary of Sister's estate, totaling around $40,000. Novalee builds a new home for herself and
Americus on Sister's land.
</item 98>

<item 99>
Margaret McWade
Two years after performing in her last movie, Margaret McWade died on April 1, 1956, in Los Angeles at the age of 83. She was buried in her hometown of Chicago,
Illinois, in the Rosehill Cemetery.
</item 99>

<item 100>
An Unseen Enemy
An Unseen Enemy is a 1912 Biograph Company short silent film directed by D. W. Griffith, and was the first film to be made starring the actresses Lillian Gish
and Dorothy Gish. A critic of the time stated that "the Gish sisters gave charming performances in this one-reel film". The film was shot in Fort Lee, New
Jersey where early film studios in America's first motion picture industry were based at the beginning of the 20th century.
</item 100>
=== END ITEM id=62ed4645feaad793 ===

=== ITEM id=d438458ebd4fa547 ===
Gold sentences and facts:
Sentence 0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 0.0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx.
  Fact 0.1: The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 0.2: The Yankees are one of two major league clubs based in New York City.
  Fact 0.3: The other major league club based in New York City is the National League's New York Mets.
  Fact 0.4: In its early season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles).
  Fact 0.5: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 0.6: Frank Farrell and Bill Devery moved the franchise to New York City and renamed the club the New York Highlanders.
  Fact 0.7: The Highlanders were officially renamed the Yankees.
Sentence 1: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 1.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 1.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 1.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 1.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 1.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 1.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 19 World Series and won 6.
  Fact 1.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 2: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 2.0: MVP voting takes place before the postseason.
  Fact 2.1: The MVP results are not announced until after the World Series.
  Fact 2.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 2.3: The BBWAA reduced that number to two per league city in 1961.
  Fact 2.4: The BBWAA does not offer a clear-cut definition of what most valuable means.
  Fact 2.5: The BBWAA leaves the judgment of most valuable to the individual voters.
Sentence 3: Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring, Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville, Massachusetts) 18 Richard Stahl Baltimore Orioles Newton County HS (Covington, Georgia) 19 Alex Ríos Toronto Blue Jays OF San Pedro Martin HS (Guaynabo, PR) 20 Vince Faison San Diego Padres OF Toombs County HS (Lyons, Georgia) 21 Larry Bigbie Baltimore Orioles OF Ball State University 22 Matt Ginter Chicago White Sox Mississippi State University 23 Keith Reed Baltimore Orioles OF Providence College 24 Kurt Ainsworth San Francisco Giants Louisiana State University 25 Mike MacDougal Kansas City Royals Wake Forest University 26 Ben Christensen Chicago Cubs Wichita State University 27 David Walling New York Yankees University of Arkansas 28 Gerik Baxter San Diego Padres Edmonds Woodway HS (Edmonds, Washington) 29 Omar Ortíz San Diego Padres University of Texas - Pan American 30 Chance Caple St. Louis Cardinals Texas A&M University
  Fact 3.0: Josh Hamilton, OF, was picked by the Tampa Bay Devil Rays from Athens Drive HS (Raleigh, North Carolina).
  Fact 3.1: Josh Beckett was picked by the Florida Marlins from Spring HS (Spring, Texas).
  Fact 3.2: Eric Munson was picked by the Detroit Tigers from the University of Southern California.
  Fact 3.3: Corey Myers, SS, was picked by the Arizona Diamondbacks from Desert Vista HS (Phoenix, Arizona).
  Fact 3.4: Pick 5: B.J. Garbe, OF and P, was picked by the Minnesota Twins from Moses Lake HS (Moses Lake, Washington).
  Fact 3.5: Pick 6: Josh Girdley was picked by the Montreal Expos from Jasper HS (Jasper, Texas).
  Fact 3.6: Pick 7: Kyle Snyder was picked by the Kansas City Royals from the University of North Carolina.
  Fact 3.7: Pick 8: Bobby Bradley was picked by the Pittsburgh Pirates from Wellington Community HS (Wellington, Florida).
  Fact 3.8: Pick 9: Barry Zito was picked by the Oakland Athletics from the University of Southern California.
  Fact 3.9: Pick 10: Ben Sheets was picked by the Milwaukee Brewers from Northeast Louisiana University.
  Fact 3.10: Pick 11: Ryan Christianson was picked by the Seattle Mariners from Arlington HS (Riverside, California).
  Fact 3.11: Pick 12: Brett Myers was picked by the Philadelphia Phillies from Englewood Senior HS (Jacksonville, Florida).
  Fact 3.12: Pick 13: Mike Paradis was picked by the Baltimore Orioles from Clemson University.
  Fact 3.13: Pick 14: Ty Howington was picked by the Cincinnati Reds from Hudson's Bay HS (Vancouver, Washington).
  Fact 3.14: Pick 15: Jason Stumm was picked by the Chicago White Sox from Centralia HS (Centralia, Washington).
  Fact 3.15: Pick 16: Jason Jennings was picked by the Colorado Rockies from Baylor University.
  Fact 3.16: Pick 17: Rick Asadoorian, OF, was picked by the Boston Red Sox from Northbridge HS (Whitinsville, Massachusetts).
  Fact 3.17: Pick 18: Richard Stahl was picked by the Baltimore Orioles from Newton County HS (Covington, Georgia).
  Fact 3.18: Pick 19: Alex Rios, OF, was picked by the Toronto Blue Jays from San Pedro Martin HS (Guaynabo, PR).
  Fact 3.19: Pick 20: Vince Faison, OF, was picked by the San Diego Padres from Toombs County HS (Lyons, Georgia).
  Fact 3.20: Pick 21: Larry Bigbie, OF, was picked by the Baltimore Orioles from Ball State University.
  Fact 3.21: Pick 22: Matt Ginter was picked by the Chicago White Sox from Mississippi State University.
  Fact 3.22: Pick 23: Keith Reed, OF, was picked by the Baltimore Orioles from Providence College.
  Fact 3.23: Pick 24: Kurt Ainsworth was picked by the San Francisco Giants from Louisiana State University.
  Fact 3.24: Pick 25: Mike MacDougal was picked by the Kansas City Royals from Wake Forest University.
  Fact 3.25: Pick 26: Ben Christensen was picked by the Chicago Cubs from Wichita State University.
  Fact 3.26: Pick 27: David Walling was picked by the New York Yankees from the University of Arkansas.
  Fact 3.27: Pick 28: Gerik Baxter was picked by the San Diego Padres from Edmonds Woodway HS (Edmonds, Washington).
  Fact 3.28: Pick 29: Omar Ortiz was picked by the San Diego Padres from the University of Texas - Pan American.
  Fact 3.29: Pick 30: Chance Caple was picked by the St. Louis Cardinals from Texas A&M University.

Retrieved items:
<item 1>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 1>

<item 2>
1999 Major League Baseball draft
Massachusetts) 18 Richard Stahl Baltimore Orioles Newton County HS (Covington, Georgia) 19 Alex Ríos Toronto Blue Jays OF San Pedro Martin HS (Guaynabo, PR) 20
Vince Faison San Diego Padres OF Toombs County HS (Lyons, Georgia) 21 Larry Bigbie Baltimore Orioles OF Ball State University 22 Matt Ginter Chicago White Sox
Mississippi State University 23 Keith Reed Baltimore Orioles OF Providence College 24 Kurt Ainsworth San Francisco Giants Louisiana State University 25 Mike
MacDougal Kansas City Royals Wake Forest University 26 Ben Christensen Chicago Cubs Wichita State University 27 David Walling New York Yankees University of
Arkansas 28 Gerik Baxter San Diego Padres Edmonds Woodway HS (Edmonds, Washington) 29 Omar Ortíz San Diego Padres University of Texas - Pan American 30 Chance
Caple St. Louis Cardinals Texas A&M University
</item 2>

<item 3>
1999 Major League Baseball draft
Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring,
Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe
Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University
of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern
California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett
Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds
Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor
University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville,
</item 3>

<item 4>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 4>

<item 5>
Miguel Cabrera
José Miguel Cabrera Torres (born April 18, 1983), commonly known as Miguel Cabrera and nicknamed "Miggy", is a Venezuelan professional baseball player. He is
the first baseman for the Detroit Tigers of Major League Baseball (MLB). Since his debut in 2003 he has been a two-time American League (AL) Most Valuable
Player (MVP) award winner, a four-time AL batting champion, and an 11-time MLB All-Star. He has played at first and third base for most of his major league
career, but primarily played left and right field before 2006. He claimed the 17th MLB Triple Crown in 2012, the first to do so in 45 seasons.
</item 5>

<item 6>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 6>

<item 7>
Major League Baseball draft
While many NHL, NBA, and NFL draftees will eventually reach their respective leagues, the vast majority of players selected in the first - year player draft
will never play in a single MLB game, including many first - rounders. For example, only 31 of 52 first - round draft picks in the 1997 draft eventually made a
big - league appearance, and only 13 of those 31 appeared in more than 100 games as of 2009. In 1997's sixth round, only five of the 30 players selected
eventually made a big league appearance, and only two of those five (Tim Hudson and Matt Wise) played more than 40 innings in the majors. Further illustrating
the unpredictability of the draft's middle and later rounds, none of the 30 players selected in the 18th round ever reached the major leagues, but the 19th
round eventually produced an all - star and World Series MVP, David Eckstein.
</item 7>

<item 8>
Major League Baseball draft
The first amateur draft was held in 1965. Unlike most sports drafts, the first - year player draft is held mid-season, in June. Another distinguishing feature
of this draft in comparison with those of other North American major professional sports leagues is its sheer size: under the current collective bargaining
agreement the draft lasts 40 rounds, plus compensatory picks. In contrast, the NFL draft lasts for seven rounds (a maximum of 256 selections), the NHL entry
draft lasts seven rounds and roughly 215 picks, and the NBA draft lasts for only two rounds (60 selections).
</item 8>

<item 9>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 9>

<item 10>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 10>
=== END ITEM id=d438458ebd4fa547 ===
