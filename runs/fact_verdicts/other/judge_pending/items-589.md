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

=== ITEM id=9dae81beaae9685d ===
Gold sentences and facts:
Sentence 0: The season is scheduled to be released on March 8 , 2018 .
  Fact 0.0: The season is scheduled to be released on March 8, 2018.

Retrieved items:
<item 1>
Jessica Jones (season 2)
Jump up ^ Arrant , Christ ( April 6 , 2017 ) . `` Maleficent Actor Cast As ' Undisclosed Character ' For Jessica Jones ' 2nd Season '' . Newsarama . Archived
from the original on April 8 , 2017 . Retrieved April 8 , 2017 . Jump up ^ Hood , Cooper ( March 19 , 2017 ) . `` The Defenders Has Finished Filming '' . Screen
Rant . Archived from the original on March 20 , 2017 . Retrieved March 19 , 2017 . Jump up ^ Russell , Scarlett ( May 11 , 2016 ) . `` Defenders and Jessica
Jones season 2 will be filmed back to back , says Krysten Ritter '' . Digital Spy . Archived from the original on May 12 , 2016 . Retrieved May 12 , 2016 . Jump
up ^ Zegers , Kelly ( June 6 , 2017 ) . `` Netflix hit ' Jessica Jones ' films at Long Island Aquarium '' . Northforker .
</item 1>

<item 2>
Jessica Jones (season 2)
By that month , Leah Gibson had also joined the cast , in the role of Ingrid . In April 2017 , Janet McTeer was cast in an undisclosed role , described as
someone who has `` an enormous impact on Jessica 's life . '' In August , David Tennant was confirmed to be reprising his role as Kilgrave . Filming ( edit )
Filming began the week of April 3 , 2017 in New York City , once again using the working title Violet . This followed the end of production on The Defenders in
March , with Ritter having indicated in May 2016 that the season would film back - to - back with The Defenders . Filming occurred at the Long Island Aquarium
and Exhibition Center . Filming for the season wrapped on September 14 , 2017 . Approaching the second season , Rosenberg wanted to increase the number of
female directors working on the series as a further push for representation .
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
`` JESSICA JONES Renewed For Second Season '' . Newsarama . Archived from the original on January 18 , 2016 . Retrieved January 18 , 2016 . ^ Jump up to : Beard
, Jim ( February 3 , 2016 ) . `` Rachael Taylor Deals with Trish Walker 's Inner Demons in ' Marvel 's Jessica Jones ' '' . Marvel.com . Archived from the
original on February 5 , 2016 . Retrieved February 5 , 2016 . ^ Jump up to : Beard , Jim ( February 5 , 2016 ) . `` Carrie - Anne Moss Pays for Hogarth 's Sins
in ' Marvel 's Jessica Jones ' '' . Marvel.com . Archived from the original on February 6 , 2016 . Retrieved February 6 , 2016 . ^ Jump up to : Perry , Spencer
( August 17 , 2017 ) . `` Jessica Jones Season 2 Set Photos Tease How Kilgrave Returns '' . ComingSoon.net .
</item 4>

<item 5>
Jessica Jones (season 2)
Deadline.com . Archived from the original on November 19 , 2015 . Retrieved November 18 , 2015 . ^ Jump up to : Ritter , Stephanie ( May 12 , 2016 ) . Jessica
Jones Season Two Details Revealed ! ( Exclusive ! ) . Nerdist Industries . Retrieved May 14 , 2016 . Jump up ^ Schwartz , Terri ( January 17 , 2016 ) . `` How
Jessica Jones ' Final Triumph Is n't An Easy Resolution '' . IGN . Archived from the original on January 19 , 2016 . Retrieved January 19 , 2016 . Jump up ^
Goldman , Eric ( January 17 , 2016 ) . `` Jessica Jones : Rachael Taylor on Trish 's Potential Hellcat Future in Season 2 '' . IGN . Archived from the original
on January 18 , 2016 . Retrieved January 18 , 2016 . Jump up ^ Radish , Christina ( January 28 , 2016 ) .
</item 5>

<item 6>
Jessica Jones (season 2)
People do n't just heal '' . She added that Jones ' killing of Kilgrave at the end of the first season was `` a life changing experience '' and something that
would affect the character going forward . Rosenberg also stated that the season would be `` about digging deeper into this chaos and peeling back those layers
( of Jones ' life ) , just going to the core of her being '' after the first season focused on Jones ' trauma and facing her abuser . Casting ( edit ) After the
season was ordered , several main cast members revealed that they would return for the second season , including Ritter as Jessica Jones , Rachael Taylor as
Patricia `` Trish '' Walker , and Carrie - Anne Moss as Jeri Hogarth . Eka Darville also reprises his role as Malcolm Ducasse . In March 2017 , J.R. Ramirez was
cast as Oscar , which was revealed in July after the airing of his character 's death on Power . By that month , Leah Gibson had also joined the cast , in the
role of Ingrid .
</item 6>

<item 7>
Jessica Jones (season 2)
There 's a lot to mine from in her backstory and in her present day situation '' . Actress Krysten Ritter said that the second season would evolve from the
first , and that for Jones , `` The first season was in her head and the second season is in her heart , '' adding that Jones `` is in a pretty dark headspace
'' at the beginning of the season and that the season would be `` more of an emotional thriller this time . '' On whether Tennant could return for the second
season , Rosenberg said , `` Sure , when you have David Tennant , you want him around forever ... But the show is called Jessica Jones and the story is about
Jessica 's arc and how does that play out in its best form ? '' It was noted that Kilgrave would be `` hard to top '' though , with Marvel Television head Jeph
Loeb saying , `` One of the things that 's important about any Marvel show is your hero is often defined by how strong your antagonist is , '' with Rosenberg
adding that the objective for the new villain , or villains , for the season would be not to match or do what was done with Kilgrave .
</item 7>

<item 8>
Jessica Jones (season 2)
They are joined by Leah Gibson and J.R. Ramirez . The second season was ordered in January 2016 , with filming beginning in April 2017 , back - to - back with
the miniseries Marvel 's The Defenders . Filming concluded in September 2017 . The season is scheduled to be released on March 8 , 2018 . Contents ( hide ) 1
Cast 1.1 Main 1.2 Notable guests 2 Production 2.1 Development 2.2 Writing 2.3 Casting 2.4 Filming 3 Release 3.1 Marketing 4 References 5 External links Cast (
edit ) Further information : List of Jessica Jones characters Main ( edit ) Krysten Ritter as Jessica Jones Rachael Taylor as Patricia `` Trish '' Walker Carrie
- Anne Moss as Jeri Hogarth Eka Darville as Malcolm Ducasse Leah Gibson as Ingrid J.R.
</item 8>

<item 9>
Jessica Jones (season 2)
Ramirez as Oscar Notable guests ( edit ) David Tennant as Kilgrave Production ( edit ) Development ( edit ) In January 2015 , Netflix COO Ted Sarandos stated
that Jessica Jones the series was `` eligible to go into multiple seasons for sure '' and Netflix would look at `` how well ( they ) are addressing both the
Marvel fanbase but also the broader fanbase '' in terms of determining if additional seasons would be appropriate . In July 2015 , Sarandos said some of the
Defender series would `` selectively have multiple seasons as they come out of the gate , '' with series showrunner Melissa Rosenberg saying she was hopeful
Jessica Jones would get an additional season before Marvel 's The Defenders . Rosenberg later expanded on this , saying that Marvel Television and Netflix were
working out the placement of a potential second season , though `` ( i ) t might not be possible from a logistical standpoint '' to have a second season of
Jessica Jones debut before The Defenders ; Sarandos later confirmed this to be the case , stating that the season would air after The Defenders released in 2017
.
</item 9>

<item 10>
Jessica Jones (season 2)
On January 17 , 2016 , Netflix ordered a second season of 13 episodes . Raelle Tucker joined the season as an executive producer and writer , replacing Liz
Friedman from the first season , who departed the series to work on the pilot for the ABC series , Conviction . Writing ( edit ) Rosenberg and the season 's
writers were halfway through the writing process by August 2016 , with the scripts completed by the end of October 2016 . With The Defenders releasing before
the season , Rosenberg used the miniseries as an opportunity to help `` set up '' elements for the season , working with The Defenders executive producers and
writers Doug Petrie and Marco Ramirez to do so . Rosenberg wanted to `` continue with ( the Jessica Jones ) character '' in the season , saying , `` She 's a
very damaged character , her damage goes beyond ( David Tennant 's ) Kilgrave . There 's a lot to mine from in her backstory and in her present day situation ''
.
</item 10>

<item 11>
Jessica Jones (season 2)
This was a goal that `` Marvel was completely on board with '' , and given the demand of many talented female directors at the time , the series ' producers
looked to book only female directors first , and approach male directors later in the pre-production phase if needed . Another member of the production
suggested that the series book only female directors for the season , which Rosenberg `` had n't contemplated ( as a ) concept prior to that conversation '' .
She quickly made that the goal of the production , and in October 2016 , Rosenberg confirmed that all 13 episodes of the season would be directed by women .
Release ( edit ) The second season of Jessica Jones is scheduled to be released on March 8 , 2018 , on the streaming service Netflix worldwide , in Ultra HD 4K
and high dynamic range . Marketing ( edit ) In December 2017 , a teaser trailer for the season was released , along with announcing the season release date .
References ( edit ) ^ Jump up to : Arrant , Chris ( January 17 , 2016 ) . `` JESSICA JONES Renewed For Second Season '' . Newsarama .
</item 11>

<item 12>
Jessica Jones (season 2)
IGN . Archived from the original on August 10 , 2016 . Retrieved August 9 , 2016 . ^ Jump up to : Ge , Linda ( January 17 , 2016 ) . `` ' Jessica Jones '
Showrunner on Season 2 : ' Her Damage Goes Beyond Killgrave ' '' . TheWrap . Archived from the original on January 18 , 2016 . Retrieved January 18 , 2016 . ^
Jump up to : Atkinson , S. ( August 18 , 2017 ) . `` ' Jessica Jones ' Season 2 Clues From Krysten Ritter Should Get Fans Jonsin ' For New Episodes '' . Bustle
. Archived from the original on August 21 , 2017 . Retrieved August 21 , 2017 . ^ Jump up to : Li , Shirley ( December 8 , 2017 ) . `` Marvel 's Jessica Jones :
David Tennant 's Kilgrave returns to torment Jessica in season 2 first look '' . Entertainment Weekly .
</item 12>

<item 13>
Jessica Jones (season 2)
`` ' Jessica Jones ' : Raelle Tucker Joins Netflix Series As Executive Producer '' . Deadline.com . Archived from the original on April 1 , 2016 . Retrieved
March 31 , 2016 . ^ Jump up to : Dibdin , Emma ( September 20 , 2016 ) . `` What To Expect From the Second Season of Jessica Jones '' . Esquire . Archived from
the original on September 20 , 2016 . Retrieved September 20 , 2016 . ^ Jump up to : Ryan , Maureen ( October 22 , 2016 ) . `` ' Jessica Jones ' Hires All Women
Directors for Season 2 , Showrunner Says '' . Variety . Archived from the original on October 23 , 2016 . Retrieved October 23 , 2016 . ^ Jump up to : Schwartz
, Terri ( August 9 , 2016 ) . `` Jessica Jones Showrunner Melissa Rosenberg Previews The Defenders Aftermath And Season 2 Plans '' . IGN . Archived from the
original on August 10 , 2016 .
</item 13>

<item 14>
Jessica Jones (season 2)
Retrieved August 14 , 2017 . Jump up ^ Schwartz , Terri ( January 7 , 2015 ) . `` Netflix announces ' Daredevil , ' ' Bloodline , ' ' Kimmy Schmidt ' premiere
dates '' . Zap2It . Archived from the original on January 10 , 2015 . Retrieved January 10 , 2015 . Jump up ^ Goldman , Eric ( July 28 , 2015 ) . `` Netflix On
Marvel Series Release Plan And If Punisher Could Get A Spinoff '' . IGN . Archived from the original on July 28 , 2015 . Retrieved July 28 , 2015 . Jump up ^
Weintraub , Steve ( October 12 , 2015 ) . `` Krysten Ritter & Showrunner Melissa Rosenberg Talk ' Jessica Jones ' at NYCC '' . Collider . Archived from the
original on October 14 , 2015 . Retrieved October 15 , 2015 . Jump up ^ Ryan , Maureen ( November 20 , 2015 ) .
</item 14>

<item 15>
Jessica Jones (season 2)
`` Netflix hit ' Jessica Jones ' films at Long Island Aquarium '' . Northforker . Archived from the original on June 12 , 2017 . Retrieved June 12 , 2017 . Jump
up ^ Ridgely , Charlie ( September 15 , 2017 ) . `` Filming Wraps on ' Jessica Jones ' Season 2 '' . Comicbook.com . Archived from the original on September 15
, 2017 . Retrieved September 15 , 2017 . ^ Jump up to : Ramos , Dino - Ray ( December 9 , 2017 ) . `` ' Marvel 's Jessica Jones ' : Season 2 Premiere Date Set
For Netflix Superhero Series '' . Deadline.com . Archived from the original on December 10 , 2017 . Retrieved December 10 , 2017 . Jump up ^ `` Marvel 's
Jessica Jones '' . Netflix . Archived from the original on September 7 , 2016 . Retrieved September 7 , 2016 .
</item 15>

<item 16>
Jessica Jones (season 2)
Retrieved September 7 , 2016 . External links ( edit ) Marvel 's Jessica Jones on IMDb Marvel 's Jessica Jones at TV.com Jessica Jones Brian Michael Bendis
Michael Gaydos Supporting characters Luke Cage Carol Danvers Jessica Drew Ben Urich Enemies Man Mountain Marko Purple Man Publications Alias The Pulse Jessica
Jones In other media Jessica Jones season 1 characters Related articles Daily Bugle New Avengers Marvel Cinematic Universe Feature films Phase One Iron Man The
Incredible Hulk Iron Man 2 Thor Captain America : The First Avenger The Avengers accolades Phase Two Iron Man 3 Thor : The Dark World Captain America : The
Winter Soldier Guardians of the Galaxy Avengers : Age of Ultron Ant - Man Phase Three Captain America : Civil War Doctor Strange Guardians of the Galaxy Vol. 2
Spider - Man : Homecoming Thor : Ragnarok Black Panther Avengers : Infinity War production Ant - Man and the Wasp Untitled Avengers film production Television
series ABC Agents of S.H.I.E.L.D.
</item 16>

<item 17>
Jessica Jones (season 2)
Jessica Jones ( season 2 ) - wikipedia Jessica Jones ( season 2 ) Jump to : navigation , search Jessica Jones ( season 2 ) Promotional poster Starring Krysten
Ritter Rachael Taylor Carrie - Anne Moss Eka Darville Leah Gibson J.R. Ramirez Country of origin United States Release Original network Netflix Season
chronology ← Previous Season 1 List of Jessica Jones episodes The second season of the American web television series Jessica Jones , which is based on the
Marvel Comics character of the same name , follows Jones as she takes on a new case after the events surrounding her encounter with Kilgrave . It is set in the
Marvel Cinematic Universe ( MCU ) , sharing continuity with the films and other television series of the franchise . The season will be produced by Marvel
Television in association with ABC Studios and Tall Girls Productions , with Melissa Rosenberg serving as showrunner . Krysten Ritter stars as Jones , with
Rachael Taylor , Carrie - Anne Moss , and Eka Darville also returning from the first season . They are joined by Leah Gibson and J.R. Ramirez .
</item 17>

<item 18>
Jessica Jones (season 2)
Jump up ^ Ryan , Maureen ( November 20 , 2015 ) . `` ' Jessica Jones ' Showrunner Melissa Rosenberg Talks About Her Tough Heroine '' . Variety . Archived from
the original on November 21 , 2015 . Retrieved November 21 , 2015 . Jump up ^ Fitzpatrick , Kevin ( July 27 , 2016 ) . `` New ' Jessica Jones , ' ' Daredevil '
and ' Punisher ' No Earlier Than 2018 ? '' . ScreenCrush . Archived from the original on July 29 , 2016 . Retrieved July 28 , 2016 . Jump up ^ Friedlander ,
Whitney ( January 17 , 2016 ) . `` ' Jessica Jones ' Renewed for Season 2 on Netflix '' . Variety . Archived from the original on January 17 , 2016 . Retrieved
January 18 , 2016 . Jump up ^ Andreeva , Nellie ( March 31 , 2016 ) . `` ' Jessica Jones ' : Raelle Tucker Joins Netflix Series As Executive Producer '' .
</item 18>

<item 19>
Jessica Jones (season 2)
Jump up ^ Radish , Christina ( January 28 , 2016 ) . `` ' Jessica Jones ' Cast on Season 2 Possibilities , Sex Scenes , and ' Luke Cage ' '' . Collider.com .
Archived from the original on January 29 , 2016 . Retrieved January 29 , 2016 . Jump up ^ Roots , Kimberley ( July 31 , 2017 ) . `` Power 's J.R. Ramirez Breaks
Down Julio 's Ultimate Mistake , Plus : What Marvel Show Is He Headed To ? '' . TVLine . Archived from the original on August 1 , 2017 . Retrieved August 1 ,
2017 . Jump up ^ Hibberd , Jame ( April 6 , 2017 ) . `` Jessica Jones casts Oscar nominee in major season 2 mystery role '' . Entertainment Weekly . Archived
from the original on April 6 , 2017 . Retrieved April 6 , 2017 . Jump up ^ Arrant , Christ ( April 6 , 2017 ) .
</item 19>

<item 20>
Jessica Jones (season 2)
Entertainment Weekly . Archived from the original on December 28 , 2017 . Retrieved December 28 , 2017 . Jump up ^ Bentley , Jean ( January 18 , 2016 ) . `` Do
Jessica Jones and Luke Cage Have a Future ? Krysten Ritter Hopes So '' . E !. Archived from the original on January 18 , 2016 . Retrieved January 18 , 2016 . ^
Jump up to : Abrams , Natalie ( August 12 , 2016 ) . `` Jessica Jones boss teases Jessica - Trish dynamic in season 2 '' . Entertainment Weekly . Archived from
the original on August 13 , 2016 . Retrieved August 13 , 2016 . Jump up ^ Patten , Dominic ( November 18 , 2015 ) . `` ' Marvel 's Jessica Jones ' EP Melissa
Rosenberg On Luke Cage , Season 2 , ' Supergirl ' & Gender Parity In Hollywood '' . Deadline.com . Archived from the original on November 19 , 2015 .
</item 20>
=== END ITEM id=9dae81beaae9685d ===

=== ITEM id=097edb8350ba667c ===
Gold sentences and facts:
Sentence 0: R.H. Thomson as Matthew Cuthbert
  Fact 0.0: R.H. Thomson played the role of Matthew Cuthbert.

Retrieved items:
<item 1>
Anne (TV series)
Writing for Entertainment Weekly , Isabella Beidenharn expressed similar feelings , but , `` putting the source material aside , it 's a fine show on its own ''
, and she conceded that `` inventing a dark side might help Anne With an E fit into today 's TV landscape '' . Allison Keene , writing for Collider , agrees
that Anne is a good drama on its own terms , but allows it is `` only a fair adaptation '' of the novel , at its best in the home scenes : `` Anne with an E is
undeniably the most stylish adaptation we 've ever seen of Anne of Green Gables . But its desire to reveal more of Anne 's miserable past in order to be more
true to what the desperation of an orphan is like feels at odds with Montgomery 's story . ''
</item 1>

<item 2>
Anne (TV series)
IndieWire . Retrieved 17 June 2017 . Jump up ^ Chaney , Jen . `` Anne of Green Gables Fans , You Will Love Netflix 's Anne With an E '' . Vulture.com . New York
Magazine . Retrieved 17 June 2017 . Jump up ^ Genzlinger , Neil ( May 11 , 2017 ) . `` Review : ' Anne With an E ' Is a Rewarding Return to Green Gables '' .
The New York Times . Retrieved 17 June 2017 . Jump up ^ Hirschlag , Annie . `` ' Anne with an E ' Review : The Neflix Adpatation Hits the Nostalgia Button and
More '' . Mic.com . Mic ( media Company ) . Retrieved 17 June 2017 . Jump up ^ Nawaz , Saleema ( March 21 , 2017 ) . `` We asked an Anne of Green Gables
superfan to review the first episode of CBC 's new TV series '' . Toronto Life . Retrieved 4 June 2017 .
</item 2>

<item 3>
Anne (TV series)
When Matthew goes to pick the child up at the railway station , he finds not a boy , but a high - spirited and talkative girl , Anne Shirley . At first , the
Cuthberts are inclined to send her back , particularly after Marilla 's brooch goes missing , and Anne , in despair , runs away . Reconciled and settled in her
new home and school , Anne once again displays boundless enthusiasm which is nevertheless easily turned into despair when things go wrong , which they often do
. Slowly , her ebullient nature wins over those around her . Cast ( edit ) Main ( edit ) Amybeth McNulty as Anne Shirley Geraldine James as Marilla Cuthbert
R.H. Thomson as Matthew Cuthbert Dalila Bela as Diana Barry Lucas Jade Zumann as Gilbert Blythe Corrine Koslo as Rachel Lynde Aymeric Jett Montaz as Jerry
Baynard Others ( edit ) Jonathan Holmes as Mr. William Barry Helen Johns as Mrs. Eliza Barry Ryan Kiera Armstrong as Minnie Mary Barry Deborah Grover as
Josephine Barry Wayne Best as John Blythe Phillip Williams as Thomas Lynde David Ingram as Mr.
</item 3>

<item 4>
Anne (TV series)
Anne ( TV series ) - wikipedia Anne ( TV series ) Jump to : navigation , search Anne Also known as Anne with an E Genre Drama Created by Moira Walley - Beckett
Based on Anne of Green Gables by Lucy Maud Montgomery Screenplay by Moira Walley - Beckett Starring Amybeth McNulty Geraldine James R.H. Thomson Lucas Jade
Zumann Dalila Bela Corrine Koslo Aymeric Jett Montaz Opening theme `` Ahead by a Century '' by The Tragically Hip Country of origin Canada Original language ( s
) English No. of seasons No.
</item 4>

<item 5>
Anne (TV series)
`` CBC and Netflix renew reimagined Anne of Green Gables '' . Toronto Star . Retrieved August 3 , 2017 . Jump up ^ `` Anne ( with an E ) : Season Two Filming
Begins for CBC and Netflix Series '' . TV Series Finale . November 24 , 2017 . ^ Jump up to : `` Netflix 's ' Anne of Green Gables ' Adaptation Finds Its Anne
Shirley , Casts 2 Other Roles '' . Deadline . October 21 , 2016 . ^ Jump up to : `` Netflix 's ' Anne Of Green Gables ' Adaptation Adds Three To Cast '' .
Deadline.com . Retrieved November 21 , 2016 . Jump up ^ `` Maureen McCormick To Guest In ' The Guest Book ' ; Lucas Jade Zumann Joins ' Anne ' '' . Deadline.com
. Retrieved November 18 , 2016 . Jump up ^ Hunt , Nigel ( March 19 , 2017 ) . `` ' Ai n't your grandmother 's Anne ' : new series gives gritty Green Gables amid
glut of Anne adaptations '' . CBC News .
</item 5>

<item 6>
Anne (TV series)
of seasons No. of episodes 7 ( list of episodes ) Production Executive producer ( s ) Elizabeth Bradley Alex Sapot Sally Catto Debra Hayward Alison Owen Miranda
de Pencier Moira Walley - Beckett Producer ( s ) Susan Murdoch Cinematography Bobby Shore Running time 44 minutes Production company ( s ) Pelican Ballet
Northwood Entertainment Distributor Netflix Release Original network CBC Television Netflix ( worldwide ) Picture format 4K ( Ultra HD ) Audio format Dolby
Digital 5.1 with Descriptive Video Service track Original release March 19 , 2017 ( 2017 - 03 - 19 ) -- present ( present ) External links Website Anne ( titled
Anne with an E for international distribution on Netflix ) is a Canadian drama television series based on the 1908 novel Anne of Green Gables by Lucy Maud
Montgomery , and adapted by Emmy Award - winning writer and producer Moira Walley - Beckett . It airs on CBC in Canada , and elsewhere in the world it is
available for streaming on Netflix . The first season consists of seven episodes , with Niki Caro directing the 90 - minute season premiere .
</item 6>

<item 7>
Anne (TV series)
Jump up ^ `` Anne with an E : Season 1 '' . Metacritic . Retrieved 17 June 2017 . Jump up ^ Ashby , Emily . `` Anne with an E '' . Common Sense Media .
Retrieved 17 June 2017 . Jump up ^ Cerny , Tasha . `` ANNE WITH AN E Review : `` Episodes 1 - 3 '' `` . www.thetrackingboard.com . Retrieved 18 June 2017 . Jump
up ^ Inhat , Gwen . `` Anne With An E offers a winning , darker take on a familiar tale '' . A.V. Club . Retrieved 18 June 2017 . Jump up ^ Schneller , Johanna
( March 20 , 2017 ) . `` This Anne of Green Gables hints at miseries : What I 'm Watching '' . Toronto Star . access - date = requires url = ( help ) Jump up ^
Nguyen , Hanh . `` ' Anne with an E ' Review : A ' Breaking Bad ' Producer Updates ' Anne of Green Gables ' for Our Darker Times '' .
</item 7>

<item 8>
Anne (TV series)
7 `` Wherever You Are Is My Home '' Amanda Tapping Moira Walley - Beckett April 30 , 2017 ( 2017 - 04 - 30 ) N / A The Cuthberts vow to do whatever it takes to
save the farm which reminds Anne of the strength of friendship and love . Reception ( edit ) Critical response ( edit ) The series has achieved a rating of 88 %
on Rotten Tomatoes , the site 's critical consensus stating : `` Anne with an E uses its complex central character to offer a boldly stylish , emotionally
resonant spin on classic source material that satisfies in its own right . '' The series has received a rating of 79 on Metacritic based on fifteen reviews ,
indicating `` generally favorable reviews '' . Emily Ashby , writing for Common Sense Media , calls the series an `` exceptional '' and `` spectacular ''
interpretation , giving it four out of five stars . Tasha Cerny , contributor for the Tracking Board , praises the cinematography as lush and colourful , the
characters vibrant , and the plot `` surprisingly thrilling for a story about a young girl living in a small secluded community in the late nineteenth century .
</item 8>

<item 9>
Anne (TV series)
Numeris . Jump up ^ Brioux , Bill ( @ BillBriouxTV ) ( April 10 , 2017 ) . `` SUN onites SNET NHL TOR - COL 1181k VAN -- EDM 766k TSN CURL 1026k GLO NCISLA 1Mk
CBC ANNE 654k STORY US 546k CITY SHOTS 623k CTV SAVE HOPE 548k '' ( Tweet ) -- via Twitter . Jump up ^ Brioux , Bill ( @ BillBriouxTV ) ( April 24 , 2017 ) . ``
SJN o'nites SNet NHL TOR - WASH Game 6 3467k OTT - BOS 1284k OMNI2 TOR - WASH 121k CTV SAVE HOPE 686K CBC ANNE 656K STORY OF US 450K '' ( Tweet ) -- via Twitter
. Jump up ^ `` Anne with an E ( 2017 - ) '' . Rotten Tomatoes . Retrieved 4 January 2018 . Jump up ^ `` Anne with an E : Season 1 '' . Metacritic .
</item 9>

<item 10>
Anne (TV series)
'' She went on to call Anne Shirley an `` accidental feminist '' , and how she `` really wanted to tell this story now . '' Broadcast and Release ( edit ) The
series initially premiered on March 19 , 2017 , on CBC and aired on a weekly basis , the season finale airing on April 30 , 2017 . The series debuted on Netflix
on May 12 , 2017 , under the title Anne with an E . Episodes ( edit ) Season 1 ( 2017 ) ( edit ) No . Title Directed by Written by Original air date Can .
viewers ( millions ) `` Your Will Shall Decide Your Destiny '' Niki Caro Moira Walley - Beckett March 19 , 2017 ( 2017 - 03 - 19 ) 0.999 When a miscommunication
brings a girl , Anne Shirley , to Green Gables instead of a boy , Marilla and Matthew Cuthbert are faced with a life - changing decision .
</item 10>
=== END ITEM id=097edb8350ba667c ===

=== ITEM id=c3940a4b82e2fb54 ===
Gold sentences and facts:
Sentence 0: Martin Archer Flavin (November 2, 1883 – December 27, 1967) was an American playwright and novelist.
  Fact 0.0: Martin Archer Flavin was born on November 2, 1883.
  Fact 0.1: Martin Archer Flavin died on December 27, 1967.
  Fact 0.2: Martin Archer Flavin was an American playwright.
  Fact 0.3: Martin Archer Flavin was an American novelist.
Sentence 1: Peter Bradford Benchley (May 8, 1940 – February 11, 2006) was an American author and screenwriter.
  Fact 1.0: Peter Bradford Benchley was born on May 8, 1940.
  Fact 1.1: Peter Bradford Benchley died on February 11, 2006.
  Fact 1.2: Peter Bradford Benchley was an American author.
  Fact 1.3: Peter Bradford Benchley was an American screenwriter.

Retrieved items:
<item 1>
Martin Flavin (politician)
Martin Flavin (1841– 30 December 1916) was an Irish nationalist politician, butter merchant and prominent businessman from Cork.

 He was a Member of Parliament (MP) from 1891 to 1892 .
</item 1>

<item 2>
Edward Fitzgerald (barrister)
Edward Hamilton Fitzgerald CBE QC is an English barrister who specialises in criminal law, public law, and international human rights law.

 His work against the death penalty has led him to represent despised criminals such as: Myra Hindley, a perpetrator in the Moors murders; Mary Bell, a child
killer; Maxine Carr; Jon Venables, one of James Bulger's killers; various IRA prisoners; and Abu Hamza, the controversial Muslim cleric.

 Fitzgerald is currently the joint head of Doughty Street Chambers along with Geoffrey Robertson QC.

 Fitzgerald has been called to the Bar in a number of jurisdictions including Belize, Grenada and St Vincent, and has been granted rights of audience to appear
in cases in Hong Kong, Trinidad and Tobago, St Lucia, Bahamas, and the British Virgin Islands.

 He is also a trustee and patron of a number of charities including The Death Penalty Project and The Longford Trust.
</item 2>

<item 3>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 3>

<item 4>
Jerry Beck
Jerry Beck (born February 9, 1955 in New York City) is an American animation historian, author, blogger, and video producer.

 The author and/or editor of several books on classic American animation and classic characters, including "The 50 Greatest Cartoons" (1994), "The Animated
Movie Guide" (2005), "Not Just Cartoons: Nicktoons!"

 (2007), "The Flintstones: The Official Guide to the Cartoon Classic" (2011), "The Hanna-Barbera Treasury: Rare Art Mementos from Your Favorite Cartoon
Classics" (2007), "The SpongeBob SquarePants Experience: A Deep Dive into the World of Bikini Bottom" (2013), "Pink Panther: The Ultimate Guide" (2005), and
"Looney Tunes and Merrie Melodies: A Complete Illustrated Guide to the Warner Bros.

 Cartoons" (with Will Friedwald, 1989) alongside "The 100 Greatest Looney Tunes Cartoons" (2010).

 He is also an authority on the making of modern films, with his books detailing the art of "Mr.
</item 4>

<item 5>
Journey in the Dark
Journey in the Dark is a 1943 novel by Martin Flavin.

 It won both the 1943 Harper Prize and the 1944 Pulitzer Prize.
</item 5>

<item 6>
Rob Bottin
Robin R. Bottin (born April 1, 1959) is an American special make-up effects creator.

 Known for his collaborations with directors John Carpenter, Paul Verhoeven and David Fincher, Bottin worked with Carpenter on both "The Fog" and "The Thing",
with Verhoeven on "RoboCop", "Total Recall" and "Basic Instinct", and with Fincher on "Se7en" and "Fight Club".

 His other film credits include "Legend", "Innerspace" and "Fear and Loathing in Las Vegas".
</item 6>

<item 7>
Aaron Barrett
Aaron Asher Barrett (born August 30, 1974) is the lead singer, lead guitarist, and primary songwriter of the American ska-punk band Reel Big Fish.

 Prior to forming Reel Big Fish, Barrett played trombone in another ska-punk act, The Scholars, along with future Reel Big Fish bandmates Scott Klopfenstein and
Grant Barry.
</item 7>

<item 8>
From the Sea to the Land Beyond
From The Sea to the Land Beyond: Britain's Coast on Film is a documentary feature film directed by Penny Woolcock, with an original soundtrack by British
indie-rock band British Sea Power.

 The project was originally produced by Crossover and Sheffield Doc/Fest as part of The Space project from the BBC and the Arts Council England.

 The film was edited by Alex Fry.
</item 8>

<item 9>
Mark Benton
Mark Benton (born 16 November 1965) is an English actor, known for his roles as Eddie in "Early Doors", Howard in "Northern Lights" and Martin Pond in
"Barbara".

 Benton has also starred in BBC One drama, "Waterloo Road" as maths teacher, Daniel Chalk from 2011 to 2013 and again in 2014.
</item 9>

<item 10>
Martin Flavin
Martin Archer Flavin (November 2, 1883 – December 27, 1967) was an American playwright and novelist.
</item 10>

<item 11>
Kevin Brownlow
Kevin Brownlow (born 2 June 1938) is a British film historian, television documentary-maker, filmmaker, author, and film editor.

 Brownlow is best known for his work documenting the history of the silent era.

 Brownlow became interested in silent film at the age of eleven.

 This interest grew into a career spent documenting and restoring film.

 He has rescued many silent films and their history.

 His initiative in interviewing many largely forgotten, elderly film pioneers in the 1960s and 1970s preserved a legacy of early mass-entertainment cinema.

 Brownlow received an Academy Honorary Award at the 2nd Annual Governors Awards given by the Academy of Motion Picture Arts and Sciences on 13 November 2010.

 This was the first occasion on which an Academy Honorary Award was given to a film preservationist.
</item 11>

<item 12>
Peter Benchley
Peter Bradford Benchley (May 8, 1940 – February 11, 2006) was an American author and screenwriter.

 He is known for the bestselling novel "Jaws" and co-wrote its subsequent film adaptation with Carl Gottlieb.

 Several more of his works were also adapted for cinema, including "The Deep", "The Island", "Beast", and "White Shark".
</item 12>

<item 13>
Michael Breed
Michael S. Breed (born May 14, 1962, in Greenwich, Connecticut) is a professional golf instructor and television host.

 In 2003, he was selected as a Top 100 Instructor in America by "Golf Magazine", in 2011, he was voted one of the Top 50 Instructors in America by Golf Digest
(now 13th on this list, and #1 in the state of New York.)

, in 2012, Breed was chosen as the PGA's National Teacher of the Year.

 Prior to his time as a television host, Breed was the Head Golf Professional at Sunningdale Country Club for 12 years from 2001–2012, and the Head Golf
Professional at Birchwood Country Club, as well as the Assistant Professional at Deepdale Golf Club and Augusta National Golf Club.

 He has served on different boards for the Metropolitan PGA for over 10 years and has represented the PGA of America at the National Golf Day in Washington D.C.
since 2012.

 He is involved in charities such as The First Tee, Folds of Honor, Hope for the Warriors, Wounded Warriors Foundation and Salute Military Golf Association.
</item 13>

<item 14>
Danny Boyle
Danny Boyle (born 20 October 1956) is an English director, producer, screenwriter and theatre director, known for his work on films including "Shallow Grave",
"Trainspotting", "The Beach", "28 Days Later", "Sunshine", "Slumdog Millionaire", "127 Hours", and "Steve Jobs".

 His debut film "Shallow Grave" won the BAFTA Award for Best British Film.

 Boyle's 2008 film "Slumdog Millionaire" was nominated for ten Academy Awards and won eight, including the Academy Award for Best Director.

 He also won the Golden Globe and BAFTA Award for Best Director.

 Boyle was presented with the Extraordinary Contribution to Filmmaking Award at the 2008 Austin Film Festival, where he also introduced that year's AFF Audience
Award Winner "Slumdog Millionaire".
</item 14>

<item 15>
Charles J. Biddle (aviator)
Major Charles John Biddle (13 May 1890 – 22 March 1972) was an American aviator, attorney, and author.

 He was a flying ace during World War I.

 Postwar, he launched a career in law and wrote his memoirs.
</item 15>

<item 16>
Bill Barretta
William Paul "Bill" Barretta (born June 19, 1964) is an American puppeteer and producer who has been performing with The Muppets since 1991, when he puppeteered
the body of Sinclair family patriarch, Earl Sinclair on "Dinosaurs".

 He later developed several new characters on "Muppets Tonight", including Pepe the King Prawn, Johnny Fiama, Big Mean Carl and Bobo the Bear.

 Along with having his own Muppet characters, Barretta has taken over several of Jim Henson's roles, such as Dr. Teeth, Rowlf the Dog, Mahna Mahna and Swedish
Chef, and briefly took over Jerry Nelson's role of Lew Zealand.

 His film debut as a principal puppeteer was in 1996's "Muppet Treasure Island" as Clueless Morgan.

 In addition, Barretta has produced two of the Muppets' television films, "It's a Very Merry Muppet Christmas Movie" (2002) and "The Muppets' Wizard of Oz"
(2005).

 Barretta also provides additional voices on "Kim Possible".
</item 16>

<item 17>
Rodger Bumpass
Rodger Bumpass (born November 20, 1951) is an American actor and voice actor.

 He is best known for his long-running role as Squidward Tentacles on the American animated television series "SpongeBob SquarePants".

 He voices many other characters on the show, including Dr. Forrest and various anchovies.

 He also voiced The Chief in the animated series "Where on Earth Is Carmen Sandiego?

", and Mr. Besser, the school principal in the animated series "The Kids from Room 402".

 Bumpass has many other credits in animated films, animated television series, and video games.
</item 17>

<item 18>
John Biddle (yachting cinematographer)
John Scott Biddle (1925–2008) was a foremost yachting cinematographer and lecturer, establishing a film-making career that spanned more than forty years.

 His films captured not only the technical aspects of sailing but also the human story in events as tranquil as a Nova Scotia cruise and as grand as the
America's Cup Races.
</item 18>

<item 19>
William Flynn Martin
William Flynn Martin (born October 4, 1950) is an American energy economist, educator and international diplomat.

 Martin served as Special Assistant to President Reagan for National Security Affairs, Executive Secretary of the National Security Council in the West Wing of
the White House and Deputy Secretary of the Department of Energy during the Ronald Reagan administration.

 He was President of the Council of the University for Peace, appointed to the Council by Secretary General of the United Nations Kofi Annan and served as the
Executive Director of the Republican Platform Committee during the re-election bid of George H.W. Bush.

 He has held senior appointments and advisory positions under several Presidents including: Ronald Reagan, George H.W. Bush and George W. Bush.
</item 19>

<item 20>
Millard Webb
Millard Webb (6 December 1893 – 21 April 1935), was an American screenwriter and director.

 He directed 20 films between 1920 and 1933.

 His best-known film is the 1926 silent John Barrymore adventure "The Sea Beast" costarring Dolores Costello.

 Webb also directed the early sound Florenz Ziegfeld produced talkie "Glorifying the American Girl" released by Paramount in 1929.

 His active years were from 1916 to 1933.
</item 20>
=== END ITEM id=c3940a4b82e2fb54 ===

=== ITEM id=5570d30232ccc866 ===
Gold sentences and facts:
Sentence 0: The Rolling Stones The Rolling Stones performing at Summerfest in Milwaukee in 2015 . Left to right : Charlie Watts , Ronnie Wood , Mick Jagger and Keith Richards Background information Origin London , England Genres Rock blues Years active 1962 -- present Labels Decca London Rolling Stones Virgin ABKCO Interscope Polydor Associated acts The New Barbarians Billy Preston Faces The Pretty Things John Mayall & the Bluesbreakers Bill Wyman 's Rhythm Kings Website rollingstones.com Members Mick Jagger Keith Richards Charlie Watts Ronnie Wood Past members Brian Jones Ian Stewart Dick Taylor Bill Wyman Mick Taylor
  Fact 0.0: The Rolling Stones performed at Summerfest in Milwaukee in 2015.
  Fact 0.1: The photo shows, from left to right, Charlie Watts, Ronnie Wood, Mick Jagger and Keith Richards.
  Fact 0.2: The Rolling Stones have origin London, England.
  Fact 0.3: The Rolling Stones' genres are rock and blues.
  Fact 0.4: The Rolling Stones have been active from 1962 to the present.
  Fact 0.5: The Rolling Stones' labels include Decca, London, Rolling Stones, Virgin, ABKCO, Interscope, and Polydor.
  Fact 0.6: The Rolling Stones' associated acts include The New Barbarians, Billy Preston, Faces, The Pretty Things, John Mayall & the Bluesbreakers, and Bill Wyman's Rhythm Kings.
  Fact 0.7: The Rolling Stones' website is rollingstones.com.
  Fact 0.8: The current members of the Rolling Stones are Mick Jagger, Keith Richards, Charlie Watts, and Ronnie Wood.
  Fact 0.9: The past members of the Rolling Stones include Brian Jones, Ian Stewart, Dick Taylor, Bill Wyman, and Mick Taylor.
Sentence 1: Mick Jagger -- vocals , harmonica , rhythm guitar , percussion , keyboards ( 1962 -- present ) Keith Richards -- rhythm and lead guitar , bass guitar , vocals ( 1962 -- present ) Charlie Watts -- drums , percussion ( 1963 -- present ) Ronnie Wood -- lead and rhythm guitar , bass guitar , backing vocals ( 1975 -- present )
  Fact 1.0: Mick Jagger plays vocals, harmonica, rhythm guitar, percussion, and keyboards, and has been active from 1962 to the present.
  Fact 1.1: Keith Richards plays rhythm and lead guitar, bass guitar, and vocals, and has been active from 1962 to the present.
  Fact 1.2: Charlie Watts plays drums and percussion, and has been active from 1963 to the present.
  Fact 1.3: Ronnie Wood plays lead and rhythm guitar, bass guitar, and backing vocals, and has been active from 1975 to the present.
Sentence 2: The Rolling Stones are an English rock band formed in London , England in 1962 . The first stable line - up consisted of Brian Jones ( guitar , harmonica ) , Mick Jagger ( lead vocals ) , Keith Richards ( guitar , backing vocals ) , Bill Wyman ( bass ) , Charlie Watts ( drums ) , and Ian Stewart ( piano ) . Stewart was removed from the official line - up in 1963 but continued as a touring member until his death in 1985 . Jones left the band less than a month before his death in 1969 , having already been replaced by Mick Taylor , who remained until 1974 . After Taylor left the band , Ronnie Wood took his place in 1975 and has been on guitar in tandem with Richards ever since . Following Wyman 's departure in 1993 , Darryl Jones joined as their touring bassist . Touring keyboardists for the band have been Nicky Hopkins ( 1967 -- 1982 ) , Ian McLagan ( 1978 -- 1981 ) , Billy Preston ( through the mid-1970s ) and Chuck Leavell ( 1982 -- present ) . The band was first led by Brian Jones , but after developing into the band 's songwriters , Jagger and Richards assumed leadership when Jones was dealing with personal troubles and legal issues .
  Fact 2.0: The Rolling Stones are an English rock band.
  Fact 2.1: The Rolling Stones were formed in London, England in 1962.
  Fact 2.2: The first stable line-up of the Rolling Stones consisted of Brian Jones, Mick Jagger, Keith Richards, Bill Wyman, Charlie Watts, and Ian Stewart.
  Fact 2.3: Brian Jones played guitar and harmonica in the first stable line-up.
  Fact 2.4: Mick Jagger was the lead vocalist in the first stable line-up.
  Fact 2.5: Keith Richards played guitar and backing vocals in the first stable line-up.
  Fact 2.6: Bill Wyman played bass in the first stable line-up.
  Fact 2.7: Charlie Watts played drums in the first stable line-up.
  Fact 2.8: Ian Stewart played piano in the first stable line-up.
  Fact 2.9: Ian Stewart was removed from the official line-up in 1963.
  Fact 2.10: Ian Stewart continued as a touring member of the Rolling Stones until his death in 1985.
  Fact 2.11: Brian Jones left the Rolling Stones less than a month before his death in 1969.
  Fact 2.12: Mick Taylor replaced Brian Jones in the band.
  Fact 2.13: Mick Taylor remained in the band until 1974.
  Fact 2.14: Ronnie Wood took Mick Taylor's place in 1975 after Taylor left the band.
  Fact 2.15: Ronnie Wood has been on guitar in tandem with Keith Richards ever since 1975.
  Fact 2.16: Darryl Jones joined the Rolling Stones as their touring bassist after Bill Wyman's departure in 1993.
  Fact 2.17: Bill Wyman departed from the Rolling Stones in 1993.
  Fact 2.18: Nicky Hopkins was a touring keyboardist for the Rolling Stones from 1967 to 1982.
  Fact 2.19: Ian McLagan was a touring keyboardist for the Rolling Stones from 1978 to 1981.
  Fact 2.20: Billy Preston was a touring keyboardist for the Rolling Stones through the mid-1970s.
  Fact 2.21: Chuck Leavell has been a touring keyboardist for the Rolling Stones since 1982.
  Fact 2.22: The band was first led by Brian Jones.
  Fact 2.23: Jagger and Richards became the band's songwriters.
  Fact 2.24: Jagger and Richards assumed leadership of the band when Brian Jones was dealing with personal troubles and legal issues.

Retrieved items:
<item 1>
The Rolling Stones
4 1968 -- 1972 : `` Back to basics '' 1.5 1972 -- 1977 : Critical fluctuations and Ronnie Wood 1.6 1978 -- 1982 : Commercial peak 1.7 1983 -- 1988 : Band
turmoil and solo efforts 1.8 1989 -- 1999 : Comeback , return to popularity , and record - breaking tours 1.9 2000 -- 2011 : A Bigger Bang and continued success
1.10 2012 -- present : 50th anniversary and covers album 2 Musical development 3 Legacy 4 Tours 5 Band members 6 Discography 7 See also 8 Notes 9 References 9.1
Footnotes 9.2 Sources 10 Further reading 11 External links History ( edit ) Early History ( edit ) Keith Richards and Mick Jagger became childhood friends and
classmates in 1950 in Dartford , Kent , before the Jagger family moved to Wilmington , five miles ( 8.05 km ) away , in 1954 .
</item 1>

<item 2>
The Rolling Stones
Hail ! Rock ' n ' Roll Wingless Angels Bill Wyman Studio albums Monkey Grip Green Ice Back to Basics Songs `` In Another Land '' `` ( Si Si ) Je Suis un Rock
Star '' VIAF : 156609707 LCCN : n80123108 ISNI : 0000 0001 2192 4040 GND : 2074630 - 1 SELIBR : 333421 SUDOC : 029185149 BNF : cb13906219j ( data ) BIBSYS :
11053891 MusicBrainz : b071f9fa - 14b0 - 4217 - 8e97 - eb41da73f598 NLA : 35460187 NDL : 00629452 NKC : ko2002161839 BNE : XX98942 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=The_Rolling_Stones&oldid=837955424 '' Categories : The Rolling Stones 1962 establishments in England Atlantic Records
artists British Invasion artists British rhythm and blues boom musicians Columbia Records artists Counterculture of the 1960s Decca Records artists English
blues rock musical groups English
</item 2>

<item 3>
The Rolling Stones
Stewart was removed from the official line - up in 1963 but continued as a touring member until his death in 1985 . Jones left the band less than a month before
his death in 1969 , having already been replaced by Mick Taylor , who remained until 1974 . After Taylor left the band , Ronnie Wood took his place in 1975 and
has been on guitar in tandem with Richards ever since . Following Wyman 's departure in 1993 , Darryl Jones joined as their touring bassist . Touring
keyboardists for the band have been Nicky Hopkins ( 1967 -- 1982 ) , Ian McLagan ( 1978 -- 1981 ) , Billy Preston ( through the mid-1970s ) and Chuck Leavell (
1982 -- present ) . The band was first led by Brian Jones , but after developing into the band 's songwriters , Jagger and Richards assumed leadership when
Jones was dealing with personal troubles and legal issues .
</item 3>

<item 4>
The Rolling Stones
bass guitar , vocals ( 1962 -- present ) Charlie Watts -- drums , percussion ( 1963 -- present ) Ronnie Wood -- lead and rhythm guitar , bass guitar , backing
vocals ( 1975 -- present ) Former members Brian Jones -- rhythm guitar , harmonica , keyboards , piano , backing vocals ( 1962 -- 1969 ; died 1969 ) Ian Stewart
-- keyboards , piano ( 1962 -- 1963 ; touring 1969 , 1975 -- 1976 , 1978 , 1981 -- 1982 ; died 1985 ) Mick Taylor -- lead guitar , bass guitar , backing vocals
( 1969 -- 1974 ; guest 1981 , 2012 -- 2014 ) Bill Wyman -- bass guitar , keyboards , piano , backing vocals ( 1962 -- 1993 ;
</item 4>

<item 5>
The Rolling Stones
Mick Taylor ( pictured in 1972 ) is , in part , responsible for the Stones ' new sound in the early 1970s . Replacing Brian Jones in 1969 , Taylor came from
John Mayall 's Bluesbreakers and was a member of the Stones until 1974 The Rolling Stones were scheduled to play at a free concert for Blackhill Enterprises in
London 's Hyde Park , two days after Jones ' death ; they decided to proceed with the show as a tribute to him . The concert , their first with new guitarist
Mick Taylor , was performed in front of an estimated 250,000 fans . The performance was filmed by a Granada Television production team , and was shown on
British television as The Stones in the Park . The Blackhill Enterprises stage manager Sam Cutler introduced the Rolling Stones on to the stage by announcing ;
Let 's welcome the Greatest Rock and Roll Band in the World . Cutler repeated the description throughout their 1969 US tour , a label which has stuck to this
day ( Cutler left Blackhill Enterprises to become the Stones ' road manager following the Hyde Park concert ) .
</item 5>

<item 6>
The Rolling Stones
According to Richards , Jones named the band during a phone call to Jazz News . When asked by a journalist for the band 's name , Jones saw a Muddy Waters LP
lying on the floor ; one of the tracks was `` Rollin ' Stone '' . 1962 -- 1964 : building a following ( edit ) The back room of what was the Crawdaddy Club in
Richmond , London where the Rolling Stones had their first residency in 1963 Jones , Jagger , Richards , Stewart and Taylor played a gig billed as `` the Rollin
' Stones '' on 12 July 1962 , at the Marquee Club in London . Shortly afterwards the band went on their first tour of the UK , which they called a `` training
ground '' tour , because it was a new experience for all of them . Their material included the Chicago blues as well as Chuck Berry and Bo Diddley songs . At
that time , the line - up included neither bassist Bill Wyman , who joined in December 1962 , nor drummer Charlie Watts , who joined in January 1963 , thus
completing the band 's original rhythm section .
</item 6>

<item 7>
The Rolling Stones
( 1972 ) Goats Head Soup ( 1973 ) It 's Only Rock ' n Roll ( 1974 ) Black and Blue ( 1976 ) Some Girls ( 1978 ) Emotional Rescue ( 1980 ) Tattoo You ( 1981 )
Undercover ( 1983 ) Dirty Work ( 1986 ) Steel Wheels ( 1989 ) Voodoo Lounge ( 1994 ) Bridges to Babylon ( 1997 ) A Bigger Bang ( 2005 ) Blue & Lonesome ( 2016 )
See also ( edit ) The Rolling Stones portal Book : The Rolling Stones The Rolling Stones Museum List of highest - grossing concert tours Notes ( edit ) Jump up
^ Mick Avory himself has categorically denied `` on many occasions '' that he played with the Rollin ' Stones that night . In fact he only rehearsed twice with
them in the Bricklayers Arms pub , before they became known as the Rollin ' Stones . Jump up ^ Wyman 's book Rolling With The Stones incorrectly states the band
played the Alcove club that night . Jump up ^ The comma in the title of the song was later dropped .
</item 7>

<item 8>
The Rolling Stones
stonesexhibitionism.com . July 2016 . Archived from the original on 16 August 2017 . Retrieved 13 July 2016 . Jump up ^ Burks , John ( 27 February 1970 ) . ``
Rock & Roll 's Worst Day : The aftermath of Altamont '' . Rolling Stone . Archived from the original on 1 November 2007 . Retrieved 18 April 2007 . Jump up ^
Bangs , Lester ( 12 November 1970 ) . `` The Rolling Stones : Get Yer Ya - Ya 's Out '' . Rolling Stone . Archived from the original on 30 November 2006 .
Retrieved 28 April 2007 . Jump up ^ `` Rolling Stones at 50 : The world 's greatest rock brand turns 50 '' . The Telegraph . Archived from the original on 4 May
2017 . Retrieved 16 August 2017 . ^ Jump up to : According to the Rolling Stones . Jagger , Mick. , Loewenstein , Dora.
</item 8>

<item 9>
The Rolling Stones
keyboards , piano , backing vocals ( 1962 -- 1993 ; guest 2012 ) Early members Dick Taylor -- bass guitar ( 1962 ) Ricky Fenson -- bass guitar ( 1962 -- 1963 )
Colin Golding -- bass guitar ( 1962 -- 1963 ) Tony Chapman -- drums ( 1962 -- 1963 ) Carlo Little -- drums ( 1962 -- 1963 ) Current touring members Chuck
Leavell -- keyboards , backing vocals ( 1982 -- present ) Bernard Fowler -- backing vocals , percussion ( 1989 -- present ) Darryl Jones -- bass guitar ,
backing vocals ( 1993 -- present ) Matt Clifford -- keyboards , French horn , musical integrator ( 1989 -- 1990 , 2012 -- present ) Tim Ries -- saxophone ,
keyboards ( 1999 -- present ) Karl Denson -- saxophone ( 2014 -- present ) Sasha Allen -- backing vocals , co-lead vocals on `` Gimme Shelter '' ( 2016 --
present ) Former touring musicians Bobby Keys -- saxophone ( 1969 -- 1973 ; 1981 -- 2014 ;
</item 9>

<item 10>
The Rolling Stones
The Rolling Stones - wikipedia The Rolling Stones Jump to : navigation , search `` Rolling Stones '' redirects here . For other uses , see Rolling Stones (
disambiguation ) . For the magazine , see Rolling Stone . The Rolling Stones The Rolling Stones performing at Summerfest in Milwaukee in 2015 . Left to right :
Charlie Watts , Ronnie Wood , Mick Jagger and Keith Richards Background information Origin London , England Genres Rock blues Years active 1962 -- present
Labels Decca London Rolling Stones Virgin ABKCO Interscope Polydor Associated acts The New Barbarians Billy Preston Faces The Pretty Things John Mayall & the
Bluesbreakers Bill Wyman 's Rhythm Kings Website rollingstones.com Members Mick Jagger Keith Richards Charlie Watts Ronnie Wood Past members Brian Jones Ian
Stewart Dick Taylor Bill Wyman Mick Taylor The Rolling Stones are an English rock band formed in London , England in 1962 . The first stable line - up consisted
of Brian Jones ( guitar , harmonica ) , Mick Jagger ( lead vocals ) , Keith Richards ( guitar , backing vocals ) , Bill Wyman ( bass ) , Charlie Watts ( drums )
, and Ian Stewart ( piano ) .
</item 10>

<item 11>
The Rolling Stones
ISBN 978 - 1 - 59240 - 655 - 5 . External links ( edit ) Find more aboutThe Rolling Stonesat Wikipedia 's sister projects Media from Wikimedia Commons
Quotations from Wikiquote Data from Wikidata Discussion from Meta - Wiki Official website The Rolling Stones at Encyclopædia Britannica The Rolling Stones at
Curlie ( based on DMOZ ) `` The Rolling Stones '' . Rock and Roll Hall of Fame . The Rolling Stones at AllMusic The Rolling Stones discography at Discogs The
Rolling Stones on IMDb The Rolling Stones discography at MusicBrainz The Rolling Stones The Rolling Stones Mick Jagger Keith Richards Charlie Watts Ronnie Wood
Brian Jones Ian Stewart Mick Taylor Bill Wyman Tony Chapman Ricky Fenson Colin Golding Carlo Little Dick Taylor Video releases Let 's Spend the Night Together (
1983 ) Stones at the Max ( 1992 ) The Rolling Stones : Voodoo Lounge Live ( 1995 ) The Rolling Stones Rock and Roll Circus ( 1996 ) Bridges to Babylon Tour ' 97
-- 98 ( 1998 ) Four Flicks ( 2003 ) The Biggest Bang ( 2007 ) Ladies and Gentlemen : The Rolling Stones ( 2010
</item 11>

<item 12>
The Rolling Stones
Retrieved 12 December 2016 . Jump up ^ `` The Rolling Stones to record new album '' . torontosun.com. 24 July 2017 . Archived from the original on 16 August
2017 . Retrieved 31 July 2017 . Jump up ^ `` Rolling Stones Collect Rare BBC Recordings for ' On Air ' ( by Daniel Kreps ) '' . rollingstone.com. 6 October 2017
. Retrieved 26 October 2017 . Jump up ^ Savage , Mark ( 26 February 2018 ) . `` Rolling Stones to tour UK in 2018 '' . BBC News . Retrieved 27 February 2018 .
Jump up ^ `` Top 10 Brian Jones Rolling Stones Songs '' . Ultimate Classic Rock . Archived from the original on 25 July 2017 . Retrieved 18 August 2017 . Jump
up ^ `` Top 10 Brian Jones Rolling Stones Multi-Instrumentalist Songs '' . Ultimate Classic Rock . Archived from the original on 10 July 2017 . Retrieved 18
August 2017 .
</item 12>

<item 13>
The Rolling Stones
They are also credited with changing the `` whole business model of popular music . '' The band has received -- and been nominated for -- multiple awards during
their 55 years as a band ; including three Grammy awards ( and 12 nominations ) , the Juno award for International Entertainer of the Year in 1991 , U.K. 's
Jazz FM Awards Album of the Year ( 2017 ) for their album Blue & Lonesome , and NME awards such as best live band and the NME award for best music film , for
their documentary Crossfire Hurricane . Tours ( edit ) Main article : The Rolling Stones concerts The Rolling Stones ' first concert was on 12 July 1962 at the
Marquee Club in London . The most documented of all the band 's concerts was the Altamont Free Concert at the Altamont Speedway in 1969 . For this concert , the
biker gang Hells Angels provided security , which resulted in a fan , Meredith Hunter , being stabbed and beaten to death by the Angels . Part of the tour and
the Altamont concert were documented in Albert and David Maysles ' film Gimme Shelter .
</item 13>

<item 14>
The Rolling Stones
Gomelsky , who had no written agreement with the band , was not consulted . Initially , Oldham tried to apply the strategy used by Brian Epstein , the Beatles '
manager : making the band members wear suits . Later , he changed his mind and imagined a band which contrasted with the Beatles , featuring unmatched clothing
, long hair , an unclean appearance . He later said he wanted to make the Stones `` a raunchy , gamy , unpredictable bunch of undesirables '' and to ``
establish that the Stones were threatening , uncouth and animalistic '' . Stewart left the official line - up , but remained road manager and touring
keyboardist . On Stewart 's decision , Oldham later said `` Well , he just does n't look the part , and six is too many for ( fans ) to remember the faces in
the picture . '' Later , Oldham reduced the ages of the band members in publicity to make them appear as teenagers . Decca Records , which had declined to enter
into a deal with the Beatles , gave the Rolling Stones a recording contract with favourable terms .
</item 14>

<item 15>
The Rolling Stones
Musical development ( edit ) See also : Instruments played by the Rolling Stones A copy of `` Micawber '' , Keith Richards ' signature Telecaster model , in the
Fender Guitar Factory Museum The Rolling Stones have assimilated various musical genres into their own collective sound . Throughout the band 's career , their
musical contributions have been marked by a continual reference and reliance on musical styles including blues , psychedelia , R&B , country , folk , reggae ,
dance , and world music , exemplified by Jones ' collaboration with the Master Musicians of Jajouka , as well as traditional English styles that use stringed
instrumentation like harps . Brian Jones experimented with the use of non-traditional instruments such as the sitar and slide guitar in their early days . The
group started out covering early rock ' n ' roll and blues songs , and have never stopped playing live or recording cover songs . Jagger and Richards shared an
admiration of Jimmy Reed , Muddy Waters , Howlin ' Wolf , and Little Walter , which influenced Brian Jones , of whom Richards says , `` He was more into T -
Bone Walker and jazz blues stuff .
</item 15>

<item 16>
The Rolling Stones
Rolling With the Stones New York : DK Publishing , 2002 . 122 . Print Jump up ^ `` Mick Jagger '' entry , Contemporary Musicians , Volume 53 . Thomson Gale ,
2005 . Jump up ^ Januszczak , Waldemar . `` The Rolling Stones up close '' . Retrieved 2017 - 10 - 06 . Jump up ^ `` The Rolling Stones '' . Rock & Roll Hall of
Fame . Retrieved 2017 - 10 - 06 . Jump up ^ Haslam , Dave ( 2015 - 08 - 13 ) . Life After Dark : A History of British Nightclubs & Music Venues . Simon and
Schuster . ISBN 9780857207005 . Jump up ^ Jagger et al. 2003 , pp. 50 -- 51 . Jump up ^ `` Andrew Loog Oldham '' . Rock & Roll Hall of Fame . Retrieved 2017 -
10 - 19 . ^ Jump up to : Nelson 2010 , p. 20 . Jump up ^ Wyman 1990 , p. 123 .
</item 16>

<item 17>
The Rolling Stones
five miles ( 8.05 km ) away , in 1954 . In the mid-1950s , Jagger formed a garage band with his friend Dick Taylor ; the group mainly played material by Muddy
Waters , Chuck Berry , Little Richard , Howlin ' Wolf and Bo Diddley . Jagger met Richards again on 17 October 1961 on platform two of Dartford railway station
and the Chuck Berry and Muddy Waters records that Jagger was carrying revealed a common interest . A musical partnership began shortly afterwards . Richards
joined Jagger and Taylor at frequent meetings at Jagger 's house . The meetings switched to Taylor 's house in late 1961 , where the three were joined by Alan
Etherington and Bob Beckwith ; the quintet called themselves the Blues Boys . In March 1962 , the Blues Boys read about the Ealing Jazz Club in Jazz News
newspaper , which mentioned Alexis Korner 's rhythm and blues band , Blues Incorporated . The group sent a tape of their best recordings to Korner , who was
favourably impressed .
</item 17>

<item 18>
The Rolling Stones
The group sent a tape of their best recordings to Korner , who was favourably impressed . On 7 April , Korner visited Ealing Jazz Club , where they met the
members of Blues Incorporated , who included the slide guitarist Brian Jones , the keyboardist Ian Stewart and the drummer Charlie Watts . After a meeting with
Korner , Jagger and Richards started jamming with the group . Jones , no longer in a band , advertised for bandmates in Jazz Weekly , while Stewart found them a
practice space ; together they decided to start a band playing Chicago blues . Soon after , Jagger , Taylor and Richards left Blues Incorporated to join Jones
and Stewart . At the first rehearsal were also the guitarist Geoff Bradford and the vocalist Brian Knight , both of whom decided not to join the band , citing
objections to playing the Chuck Berry and Bo Diddley songs preferred by Jagger and Richards . In June 1962 the line - up of Jagger , Richards , Jones , Stewart
and Taylor was completed with the addition of the drummer Tony Chapman . According to Richards , Jones named the band during a phone call to Jazz News .
</item 18>

<item 19>
The Rolling Stones
1981 -- 2014 ; died 2014 ) Jim Price -- trumpet ( 1970 -- 1973 ) Lisa Fischer -- backing vocals , co-lead vocals on `` Gimme Shelter '' ( 1989 -- 2015 ) Billy
Preston -- keyboards , backing vocals ( 1973 -- 1977 ; died 2006 ) Nicky Hopkins -- keyboards ( 1971 -- 1973 ; died 1994 ) Ernie Watts -- saxophone ( 1981 ) Ian
McLagan -- keyboards ( 1978 -- 1981 ; died 2014 ) Blondie Chaplin -- additional guitar , backing vocals ( 1997 -- 2007 ) Ollie E. Brown -- percussion ( 1975 --
1976 ) Timeline Discography ( edit ) Main article : The Rolling Stones discography Studio albums The Rolling Stones ( 1964 , UK ) / England 's Newest Hit Makers
( 1964 , US ) 12 X 5 ( 1964 , US ) The Rolling Stones No. 2 ( 1965 , UK ) / The Rolling Stones , Now !
</item 19>

<item 20>
The Rolling Stones
By 1963 they were finding their musical stride as well as popularity , and in 1964 two unscientific opinion polls rated them as Britain 's most popular group ,
even outranking the Beatles . The name of the band was changed shortly after their first gig to `` The Rolling Stones '' . The group 's then acting manager
Giorgio Gomelsky secured a Sunday afternoon residency at the Crawdaddy Club in Richmond in February 1963 , which , Gomelsky claimed , triggered an ``
international renaissance for the blues '' . In May 1963 , The Rolling Stones signed Andrew Loog Oldham as their manager ; he was a former publicist who had
been directed to the band by his previous clients , the Beatles . Because Oldham was only nineteen and had not reached the age of majority -- he was also
younger than anyone in the band -- he could not get an agent 's licence nor sign any contracts without his mother also signing . By necessity he joined with
booking agent Eric Easton in order to secure record financing and assistance booking venues . Gomelsky , who had no written agreement with the band , was not
consulted .
</item 20>
=== END ITEM id=5570d30232ccc866 ===
