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

=== ITEM id=ae39511fd71b3805 ===
Gold sentences and facts:
Sentence 0: The poem survives in a single manuscript , the Cotton Nero A.x. , which also includes three religious narrative poems : Pearl , Purity and Patience . All are thought to have been written by the same unknown author , dubbed the `` Pearl Poet '' or `` Gawain Poet '' , since all four are written in a North West Midland dialect of Middle English .
  Fact 0.0: The poem survives in a single manuscript, the Cotton Nero A.x.
  Fact 0.1: The Cotton Nero A.x. manuscript also includes three religious narrative poems: Pearl, Purity and Patience.
  Fact 0.2: Pearl, Purity and Patience are thought to have been written by the same unknown author.
  Fact 0.3: The unknown author is dubbed the 'Pearl Poet' or 'Gawain Poet'.
  Fact 0.4: The 'Pearl Poet' or 'Gawain Poet' name is given because all four poems are written in a North West Midland dialect of Middle English.
  Fact 0.5: All four poems are written in a North West Midland dialect of Middle English.

Retrieved items:
<item 1>
Sir Gawain and the Green Knight
Gordon , revised Norman Davis , 1925 . introduction , xv . ASIN B000IPU84U Jump up ^ Peterson , Clifford J ( 1974 ) . `` The Pearl - Poet and John Massey of
Cotton , Cheshire '' . The Review of English Studies , New Series . 25 ( 99 ) : 257 -- 266 . doi : 10.1093 / res / xxv. 99.257 . ^ Jump up to : `` Sir Gawain
and the Green Knight '' . Representative Poetry Online . University of Toronto Libraries. 1 August 2002 . Archived from the original on 19 January 2007 .
Retrieved 2007 - 01 - 20 . ^ Jump up to : Brewer , Elisabeth . Sir Gawain and the Green Knight : Sources and Analogues . Woodbridge : D.S. Brewer , 1992 . ISBN
0 - 85991 - 359 - 7 ^ Jump up to : Friedman , Albert B. `` Morgan le Fay in Sir Gawain and the Green Knight . '' Speculum .
</item 1>

<item 2>
Sir Gawain and the Green Knight
`` The Green and the Gold : The Major Theme of Gawain and the Green Knight '' . College English . ( November 1958 ) 20.2 pp. 61 -- 65 . doi : 10.2307 / 372161
Jump up ^ Williams , Margaret . The Pearl Poet , His Complete Works . Random House , 1967 . ASIN B0006BQEJY Jump up ^ Lewis , John S. `` Gawain and the Green
Knight '' . College English . ( October 1959 ) 21.1 pp. 50 -- 51 ^ Jump up to : Besserman , Lawrence . `` The Idea of the Green Knight '' . ELH . ( Summer 1986
) 53.2 The Johns Hopkins University Press . pp. 219 -- 239 . Jump up ^ Hahn , Thomas . `` The Greene Knight '' . In Sir Gawain : Eleven Romances and Tales .
Western Michigan University Medieval Institute Publications , 2000 p. 314 . ISBN 1 - 879288 - 59 - 1 Jump up ^ Hahn , Thomas .
</item 2>

<item 3>
Sir Gawain and the Green Knight
doi : 10.5406 / jenglgermphil. 111.4. 0535 . Jump up ^ Hirsch , Edward ( 16 December 2007 ) . `` A Stranger in Camelot '' . The New York Times . p. 7.1 .
Retrieved 16 March 2010 . Jump up ^ Armitage , Simon ( 2007 ) . Sir Gawain and the Green Knight : A New Verse Translation . New York : Norton . ISBN 978 - 0 -
393 - 06048 - 5 . Jump up ^ Mills , Maldwyn ( 1991 ) . `` Review '' . The Yearbook of English Studies . 21 : 336 -- 337 . Jump up ^ `` Sir Gawain and the Green
Knight '' . BBC Four . 17 August 2010 . Retrieved 5 August 2012 . Jump up ^ Stone , Brian ( 1974 ) . Sir Gawain and the Green Knight . Penguin . p. 138 .
</item 3>

<item 4>
Sir Gawain and the Green Knight
The Yearbook of English Studies . 3 : 1 -- 9 . doi : 10.2307 / 3506850 . Jump up ^ The `` hyndez '' ( hinds ) first described in the poem are probably from red
deer , a species with large antlers like the American elk , while the subsequent `` dos and of oþer dere '' ( does and other deer ) likely refer to the smaller
fallow deer . ( Ong , Walter J. `` The Green Knight 's Harts and Bucks '' . Modern Language Notes . ( December 1950 ) 65.8 pp. 536 -- 539 . ) Jump up ^ Cawley ,
A.C. ' Pearl , Sir Gawain and the Green Knight ' : `` ... the Green Knight , alias Sir Bertilak , is an immensely vital person who is closely associated with
the life of nature : his greenness , the birds and flies of his decorative embroidery , his beard as great as a bush , the holly branch in his hand , the energy
he displays as a huntsman - all give him kinship with the physical world outside the castle . ''
</item 4>

<item 5>
Sir Gawain and the Green Knight
Tolkien said he was the `` most difficult character '' to interpret in Sir Gawain . His major role in Arthurian literature is that of a judge and tester of
knights , thus he is at once terrifying , friendly , and mysterious . He appears in only two other poems : The Greene Knight and King Arthur and King Cornwall .
Scholars have attempted to connect him to other mythical characters , such as Jack in the green of English tradition and to Al - Khidr , but no definitive
connection has yet been established . However , there is a possibility , as Alice Buchanan has argued , that the colour green is erroneously attributed to the
Green Knight due to the poet 's mistranslation or misunderstanding of the Irish word glas , which could either mean grey or green . In the Death of Curoi ( one
of the Irish stories from Bricriu 's Feast ) , Curoi stands in for Bertilak , and is often called `` the man of the grey mantle '' .
</item 5>

<item 6>
Sir Gawain and the Green Knight
Sir Gawain and the Green Knight - wikipedia Sir Gawain and the Green Knight Jump to : navigation , search For the 1973 film adaptation , see Gawain and the
Green Knight ( film ) . Sir Gawain and the Green Knight First page of survived manuscript , circa 14th century . Author Anonymous Country Kingdom of England
Language Middle English Genre Poem , chivalric romance , Arthurian and alliterative verse . Publication date 14th century Sir Gawain and the Green Knight (
Middle English : Sir Gawayn and þe Grene Knyȝt ) is a late 14th - century Middle English chivalric romance . It is one of the best known Arthurian stories ,
with its plot combining two types of folklore motifs , the beheading game and the exchange of winnings . The Green Knight is interpreted by some as a
representation of the Green Man of folklore and by others as an allusion to Christ . Written in stanzas of alliterative verse , each of which ends in a rhyming
bob and wheel , it draws on Welsh , Irish , and English stories , as well as the French chivalric tradition .
</item 6>

<item 7>
Sir Gawain and the Green Knight
It is an important example of a chivalric romance , which typically involves a hero who goes on a quest which tests his prowess , and it remains popular to this
day in modern English renderings from J.R.R. Tolkien , Simon Armitage , and others , as well as through film and stage adaptations . It describes how Sir Gawain
, a knight of King Arthur 's Round Table , accepts a challenge from a mysterious `` Green Knight '' who challenges any knight to strike him with his axe if he
will take a return blow in a year and a day . Gawain accepts and beheads him with his blow , at which the Green Knight stands up , picks up his head , and
reminds Gawain of the appointed time . In his struggles to keep his bargain , Gawain demonstrates chivalry and loyalty until his honour is called into question
by a test involving Lady Bertilak , the lady of the Green Knight 's castle . The poem survives in a single manuscript , the Cotton Nero A.x. , which also
includes three religious narrative poems : Pearl , Purity and Patience .
</item 7>

<item 8>
Sir Gawain and the Green Knight
Other modern translations include those by Larry Benson , Brian Stone , James Winny , Helen Cooper , W.S. Merwin , Jacob Rosenberg , William Vantuono , Joseph
Glaser , Bernard O'Donoghue , John Gardner , and Francis Ingledew . A new and illustrated translation of the work by illustrator and historian Michael Smith is
currently being crowdsourced by publisher Unbound with a planned publication date of 2018 . Sword of the Valiant ( 1984 ) , one of two film adaptations ,
starring Sean Connery as the Green Knight Film and television ( edit ) The poem has been adapted to film twice , on both occasions by writer - director Stephen
Weeks : first as Gawain and the Green Knight in 1973 and again in 1984 as Sword of the Valiant : The Legend of Sir Gawain and the Green Knight , featuring Miles
O'Keeffe as Gawain and Sean Connery as the Green Knight . Both films have been criticised for deviating from the poem 's plot . Also , Bertilak and the Green
Knight are never connected .
</item 8>

<item 9>
Sir Gawain and the Green Knight
( 1980 ) . Christopher Tolkien , ed . Sir Gawain and the Green Knight , Pearl , and Sir Orfeo . Random House . ISBN 978 - 0 - 345 - 27760 - 2 . Jump up ^ White
, Michael ( 2003 ) . Tolkien : A Biography . New American Library . ISBN 0 - 451 - 21242 - 8 . Jump up ^ Farley , Frank E. ( 1930 ) . `` Rev. of Banks , Sir
Gawain , and Andrew , Sir Gawain '' ( PDF ) . Speculum. 5 ( 2 ) : 222 -- 24 . doi : 10.2307 / 2847870 . JSTOR 2847870 . Jump up ^ Baragona , Alan ( 2012 ) . ``
Rev. of Howes , Borroff , Sir Gawain and the Green Knight '' . Journal of English and Germanic Philology. 111 ( 4 ) : 535 -- 38 . doi : 10.5406 / jenglgermphil.
</item 9>

<item 10>
Sir Gawain and the Green Knight
`` King Arthur and King Cornwall '' . In Sir Gawain : Eleven Romances and Tales . Western Michigan University Medieval Institute Publications , 2000 . p. 427 .
ISBN 1 - 879288 - 59 - 1 ^ Jump up to : Lasater , Alice E. Spain to England : A Comparative Study of Arabic , European , and English Literature of the Middle
Ages . University Press of Mississippi , 1974 . ISBN 0 - 87805 - 056 - 6 Jump up ^ Rix , Michael M. `` A Re-Examination of the Castleton Garlanding '' .
Folklore . ( June 1953 ) 64.2 pp. 342 -- 344 Jump up ^ Buchanan , Alice ( June 1932 ) . `` The Irish Framework of Sir Gawain and the Green Knight '' . PLMA. 47
( 2 ) : 315 -- 338 . doi : 10.2307 / 457878 . Jump up ^ . Friedman , Albert B. Morgan le Fay in Sir Gawain and the Green Knight . Medieval Academy of America .
</item 10>

<item 11>
Sir Gawain and the Green Knight
Erkenwald Characters Green Knight Lady Bertilak Poetic style Bob and wheel Alliterative verse Wikiquote Wikisource texts ( hide ) Sir Gawain and the Green
Knight by Pearl Poet Characters Green Knight Gawain Lady Bertilak Guinevere Morgan le Fay Caradoc Film Gawain and the Green Knight ( 1973 ) Sword of the Valiant
( 1984 ) Literature The Squire , His Knight , and His Lady The Hollowing Opera Gawain Related The Greene Knight Honi soit qui mal y pense VIAF : 174581151 LCCN
: n79068347 GND : 4125015 - 1 SUDOC : 028245075 BNF : cb12012068r ( data ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 11>

<item 12>
Sir Gawain and the Green Knight
Numbers ( edit ) The poet highlights number symbolism to add symmetry and meaning to the poem . For example , three kisses are exchanged between Gawain and
Bertilak 's wife ; Gawain is tempted by her on three separate days ; Bertilak goes hunting three times , and the Green Knight swings at Gawain three times with
his axe . The number two also appears repeatedly , as in the two beheading scenes , two confession scenes , and two castles . The five points of the pentangle ,
the poet adds , represent Gawain 's virtues , for he is `` faithful five ways and five times each '' . The poet goes on to list the ways in which Gawain is
virtuous : all five of his senses are without fault ; his five fingers never fail him , and he always remembers the five wounds of Christ , as well as the five
joys of the Virgin Mary . The fifth five is Gawain himself , who embodies the five moral virtues of the code of chivalry : `` friendship , generosity , chastity
, courtesy , and piety '' .
</item 12>

<item 13>
Sir Gawain and the Green Knight
This story may , then , provide a background to Gawain 's attempts to resist the wife of the Green Knight ; thus , the story of Sir Gawain and the Green Knight
may be seen as a tale which combines elements of the Celtic beheading game and seduction test stories . Additionally , in both stories a year passes before the
completion of the conclusion of the challenge or exchange . Some scholars disagree with this interpretation , however , as Arawn seems to have accepted the
notion that Pwyll may reciprocate with his wife , making it less of a `` seduction test '' per se , as seduction tests typically involve a Lord and Lady
conspiring to seduce a knight , seemingly against the wishes of the Lord . After the writing of Sir Gawain and the Green Knight , several similar stories
followed . The Greene Knight ( 15th -- 17th century ) is a rhymed retelling of nearly the same tale . In it , the plot is simplified , motives are more fully
explained , and some names are changed .
</item 13>

<item 14>
Sir Gawain and the Green Knight
The Independent on Sunday . Retrieved 2016 - 03 - 01 . External links ( edit ) Find more aboutSir Gawain and the Green Knightat Wikipedia 's sister projects
Definitions from Wiktionary Media from Wikimedia Commons News from Wikinews Quotations from Wikiquote Texts from Wikisource Learning resources from Wikiversity
Online texts High - resolution , full - sized scan of entire manuscript Sir Gawain and the Green Knight at Archive.org JRR Tolkien and EV Gordon 's Edition The
poem in Middle English Sir Gawain and the Green Knight public domain audiobook at LibriVox ( various translations ) Google Books results General information The
Gawain / Pearl Poet from the University of Calgary The Camelot Project Info on Sir Gawain Luminarium SGGK Website Oxford Bibliographies : Bibliography on Sir
Gawain and the Green Knight BBC documentary tour of locations thought to be found in the poem ... Holywell , the River Mersey , the ' Wild Wirral ' , the Peak
District , the Roaches , and Lud Chapel Sir Gawain Introduction - Article introducing various translations and adaptations of Sir Gawain The Pearl Poet Works
Sir Gawain and the Green Knight Pearl Patience Cleanness St.
</item 14>

<item 15>
Sir Gawain and the Green Knight
JSTOR 462158 . Jump up ^ Arthur , pp. 121 -- 123 . Jump up ^ Frye , Northrop . Anatomy of Criticism , p. 186 . ISBN 0 - 691 - 01298 - 9 ^ Jump up to : Markman ,
Alan M. `` The Meaning of Sir Gawain and the Green Knight '' . PMLA . ( September 1957 ) 72.4 pp. 574 -- 586 Jump up ^ Sir Gawain and the Green Knight , second
edition . Ed . J.R.R. Tolkien and E.V. Gordon , 1925 , note to lines 2514ff . ASIN B000IPU84U Jump up ^ The Norton Anthology of English Literature , eighth
edition , Vol . BEd Stephen Greenblatt . New York , London : W.W. Norton and Co. , 2006 , p. 213 ( footnote ) . ISBN 0 - 393 - 92833 - 0 Jump up ^ Sir Gawain
and the Green Knight , line 2529 .
</item 15>

<item 16>
Sir Gawain and the Green Knight
Davenport , The Art of the Gawain - Poet , 1978 ; J. Tambling , `` A More Powerful Life : Sir Gawain and the Green Knight '' , Haltwhistle Quarterly 9 , 1981 ;
and K. Sagar , `` Sir Gawain and the Green Girdle '' , in his Literature and the Crime Against Nature , 2005 . ^ Jump up to : Goodlad , Lauren M. ( 1987 ) ``
The Gamnes of Sir Gawain and the Green Knight '' , Comitatus : A Journal of Medieval and Renaissance Studies , Vol. 18 , Article 4 . Jump up ^ Harwood , Britton
J ( 1991 ) . `` Gawain and the Gift '' . PMLA. 106 ( 3 ) : 483 -- 99 . doi : 10.2307 / 462781 . Jump up ^ For reasons not entirely understood , the Celts used
the phrase `` a year and a day '' , to refer to exactly one year . See for example W.J. McGee 's `` The Beginning of Mathematics . '' American Anthropologist.
</item 16>

<item 17>
Sir Gawain and the Green Knight
722 . ^ Jump up to : Hulbert , J.R. `` Syr Gawayn and the Grene Knyzt ( Concluded ) '' . Modern Philology. ( April 1916 ) 13.12 pp. 689 -- 730 . Jump up ^
Jackson , I. `` Sir Gawain 's Coat of Arms . '' The Modern Language Review . ( January 1920 ) 15.1 pp. 77 -- 79 . Jump up ^ Arthur , pp. 33 -- 34 . ^ Jump up to
: Arthur , p. 34 . Jump up ^ Arthur , p. 35 . Jump up ^ Cooke , Jessica ( 1998 ) . `` The Lady 's ' Blushing ' Ring in Sir Gawain and the Green Knight '' . The
Review of English Studies . 49 ( 193 ) : 1 -- 8 . doi : 10.1093 / res / 49.193. 1 . Jump up ^ Andrew , Malcolm ; Ronald Waldron ( 1996 ) . The Poems of the
Pearl Manuscript .
</item 17>

<item 18>
Sir Gawain and the Green Knight
Also , Bertilak and the Green Knight are never connected . French / Australian director Martin Beilby directed a short ( 30 ' ) film adaptation in 2014 . There
have been at least two television adaptations , Gawain and the Green Knight in 1991 and the animated Sir Gawain and the Green Knight in 2002 . The BBC broadcast
a documentary presented by Simon Armitage in which the journey depicted in the poem is traced , using what are believed to be the actual locations . The poem
was also adapted for the Adventure Time episode ' Seventeen ' where the Green Knight arrives on Finn 's 17th birthday , issuing him the challenge , as well as a
series of follow - up games . Theatre ( edit ) The Tyneside Theatre company presented a stage version of Sir Gawain and the Green Knight at the University
Theatre , Newcastle at Christmas 1971 . It was directed by Michael Bogdanov and adapted for the stage from the translation by Brian Stone .
</item 18>

<item 19>
Sir Gawain and the Green Knight
, 1977 . pp. 126 -- 129 . ISBN 0 - 85991 - 019 - 9 Jump up ^ Burrow , J. Ricardian Poetry . London : Routledge and K. Paul , 1971 . ISBN 0 - 7100 - 7031 - 4 pp.
4 -- 5 Jump up ^ `` Sir Gawain and the Green Knight '' . The Broadview Anthology of British Literature : The Medieval Period , Vol. 1. , ed . Joseph Black , et
al. Toronto : Broadview Press , Introduction , p. 235 . ISBN 1 - 55111 - 609 - X ^ Jump up to : Nelles , William . `` The Pearl - Poet '' . Cyclopedia of World
Authors , Fourth Revised Edition Database : MagillOnLiterature Plus , 1958 . ^ Jump up to : Sir Gawain and the Green Knight , Edited J.R.R. Tolkien and E.V.
Gordon , revised Norman Davis , 1925 . introduction , xv .
</item 19>

<item 20>
Sir Gawain and the Green Knight
The Poems of the Pearl Manuscript . Exeter : University of Exeter Press . p. 273 . ISBN 0 - 85989 - 514 - 9 . Jump up ^ Borroff , Marie ( 2001 ) . Sir Gawain
and the Green Knight , Patience , Pearl : Verse Translations . New York : Norton . p. 58 . ISBN 978 - 0 - 393 - 97658 - 8 . Jump up ^ Cooke , `` The Lady 's '
Blushing , ' '' 3 . Jump up ^ Cooke , `` The Lady 's ' Blushing , ' '' 4 . Jump up ^ Cooke , `` The Lady 's ' Blushing , ' '' 2 , 5 , 7 . Jump up ^ Howard ,
Donald R. `` Structure and Symmetry in Sir Gawain '' . Speculum . ( July 1964 ) 39.3 pp. 425 -- 433 . Jump up ^ Sir Gawain and the Green Knight , Book 2 ,
Stanza 27 . Jump up ^ Kittredge , p.
</item 20>
=== END ITEM id=ae39511fd71b3805 ===

=== ITEM id=ad3bbf5359aa8c42 ===
Gold sentences and facts:
Sentence 0: Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.
  Fact 0.0: Jürgen Melzer was born on 22 May 1981.
  Fact 0.1: Jürgen Melzer was born in Vienna.
  Fact 0.2: Jürgen Melzer is an Austrian tennis player.
Sentence 1: Tom Gullikson (born September 8, 1951) is a tennis coach and former professional tennis player from the United States.
  Fact 1.0: Tom Gullikson was born on September 8, 1951.
  Fact 1.1: Tom Gullikson is a tennis coach.
  Fact 1.2: Tom Gullikson is a former professional tennis player.
  Fact 1.3: Tom Gullikson is from the United States.

Retrieved items:
<item 1>
The material compiles tennis results and player biographies. Sherwood Stewart and Ferdi Taygan won the 1982 French Open doubles and finished runner-up at the
Volvo Masters and U.S. Pro Indoor; Stewart later partnered others. Jorge Lozano, a Mexican doubles No. 4, won nine doubles titles, including two French Open
mixed doubles crowns, and captained Mexico’s Davis Cup team. Brazilian Carlos Fernandes reached the 1961 French Open quarterfinals. Argentine Javier Fr
</item 1>

<item 2>
Ferdi Taygan was a Turkish-American former pro. Indian star Mahesh Bhupathi won major mixed-doubles milestones, founded the IPTL and a tennis academy in India
and UAE, and captained India’s Davis Cup team; he and Leander Paes won the 2004 Canada Masters doubles. Other profiles include Latvian Ernests Gulbis (six ATP
titles, French Open semifinalist, former No. 10), Austrian wheelchair champion Martin Legner, former world
</item 2>

<item 3>
Jorge Lozano
Jorge Lozano (born 17 May 1963 in San Luis Potosí) is a retired professional tennis player from Mexico.

 He reached his highest doubles ranking of World No. 4 in August 1988.

 His highest singles ranking was World No. 51, achieved the following month.

 During his career, he won two mixed doubles titles at the French Open: in 1990 with Arantxa Sánchez, and in 1988 with Lori McNeil.

 He reached the round of 16 in singles at the 1988 US Open and also the semifinal in doubles that same year.

 Qualified twice for the Doubles Masters at the Royal Albert Hall in London and reached the semifinals in 1988.

 In his career, he won nine doubles titles, but no singles titles.

 He turned professional in 1986, and in his career, he won $U.S.739,424 in prize money.

 He was the first player to be beaten by Pete Sampras in the main draw of a Grand Slam tournament, at the French Open in 1989.
</item 3>

<item 4>
Carly Gullickson
Carly Gullickson (born November 26, 1986) is a former American professional tennis player.
</item 4>

<item 5>
Marc Rosset
Marc Rosset (born 7 November 1970) is a former professional tennis player from Switzerland who is best remembered for winning the men's singles gold medal at
the 1992 Olympic Games.

 He also won one Grand Slam doubles title at the French Open in 1992 partnering compatriot Jakob Hlasek.
</item 5>

<item 6>
1983 Bristol Open – Doubles
Tim Gullikson and Tom Gullikson were the defending champions, but Tim Gullikson did not participate this year.

 Tom Gullikson partnered Johan Kriek, losing in the final.
</item 6>

<item 7>
2010 Pilot Pen Tennis – Men's Doubles
Julian Knowle and Jürgen Melzer were the defending champions, but Melzer chose not to participate this year.As a result, Knowle partnered with Andy Ram, but
they lost to Robert Lindstedt and Horia Tecău in the semifinals.

 Lindstedt and Tecău went on to win the tournament, after defeating Rohan Bopanna and Aisam-ul-Haq Qureshi in the final 6–4, 7–5.
</item 7>

<item 8>
Martin Legner
Martin Legner (born December 17, 1961 in Tyrol) is a professional Austrian wheelchair tennis player who has been ranked number one for wheelchair doubles.

 Legner has won the Australian Open doubles title four times with Robin Ammerlaan since 2000, and has won eight doubles titles.

 Six of them are Australian Open Titles, the other two being French Open titles.

 He has won one French Open and one Australian Open singles title.

 He has represented his country at every Summer Paralympics since 1992, and has competed in both singles and doubles at all of those Games.

 His favorite surfaces are clay and hard court.

 As of April 7, 2007 his highest singles rank was number three.

 Also of that date, he was ranked number six for singles and doubles.

 His wheelchair is manufactured by Kronbickler.

 Legner is a fan of Bob Marley, and listens to his music aside from tennis.
</item 8>

<item 9>
Tom Gullikson
Tom Gullikson (born September 8, 1951) is a tennis coach and former professional tennis player from the United States.
</item 9>

<item 10>
Jürgen Melzer
Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.

 He reached a career-high singles ranking of world No. 8 in April 2011, and a doubles ranking of world No. 6 in September 2010.

 He is a left-handed tennis player, but is right-handed in everyday life.

 He has a younger brother, Gerald Melzer, with whom he has played doubles in several tournaments.
</item 10>

<item 11>
Julian Knowle
Julian Knowle (born 29 April 1974) is an Austrian male professional tennis player.

 Being a born left-hander, Knowle is now one of the few on the ATP Tour who plays his forehand, backhand, and even volleys double-handed.

 He was Austria's most successful doubles player in history by reaching world no. 6 in the ATP doubles rankings in January 2008, before being matched by Jürgen
Melzer, who reached no. 6 in September 2010, and overtaken by Alexander Peya, who reached no. 3 in August 2013.
</item 11>

<item 12>
Vitas Gerulaitis
Vytautas Kevin Gerulaitis (July 26, 1954 – September 17, 1994) was an American professional tennis player.

 In 1975, Gerulaitis won the men's doubles title at Wimbledon, partnering with Sandy Mayer.

 He won the men's singles title at one of the two Australian Open tournaments held in 1977 (Gerulaitis won the tournament that was held in December, while
Roscoe Tanner won the earlier January tournament).

 Gerulaitis also won two Italian Open titles, in 1977 and 1979, and the WCT Finals in Dallas, in 1978.
</item 12>

<item 13>
At the 1976 Italian Open, Adriano Panatta and Mima Jaušovec won singles; Panatta survived 11 match points in round one. Jan Kodeš and Margaret Court won the
1970 French Open. Vitas Gerulaitis won Wimbledon doubles (1975), the 1977 Australian Open, Italian Opens (1977, 1979), and 1978 WCT Finals; he also won Brussels
(1982), Ocean City (1977
</item 13>

<item 14>
Thomaz Koch
Thomaz Koch (born May 11, 1945 in Porto Alegre), is a left-handed former tennis player from Brazil, who was a quarter-finalist at the French Open, Wimbledon and
the U.S. National Championships.
</item 14>

<item 15>
2012 US Open – Men's Doubles
Jürgen Melzer and Philipp Petzschner were the defending champions, but lost in the second round to Jamie Delgado and Ken Skupski.

 Melzer and Petzschner needed a wildcard to compete because they forgot to sign up.

<br>
</item 15>

<item 16>
Iveta Benešová
Iveta Benešová (] ) (formerly Melzer, Czech: Melzerová ; born 1 February 1983) is a Czech former professional tennis player.

 She began playing tennis at age of 7 and turned professional in 1998 in Prague.

 She has won two WTA Tour events and one Grand Slam in mixed doubles partnering with Jürgen Melzer at the 2011 Wimbledon Championships.

 On 14 September 2012 she married Jürgen Melzer and adopted his family name.

 She announced her retirement from professional tennis via her Facebook page 13/08/2014.

 In 2015, she divorced Melzer and reverted to using her maiden name.
</item 16>

<item 17>
Gerald Melzer
Gerald Melzer (born 13 July 1990) is a professional Austrian tennis player.

 As a qualifier, he reached the semifinals of Münich in 2015.

 He achieved a career-high singles ranking of world No. 68 in November 2016.
</item 17>

<item 18>
2006 Generali Ladies Linz – Doubles
Gisela Dulko and Květa Peschke were the defending champions, but competed this year with different partners.

 Dulko teamed up with Michaëlla Krajicek and lost in first round to Eleni Daniilidou and Jasmin Wöhr, while Peschke teamed up with Francesca Schiavone and had
to withdrew in their semifinal match (against Corina Morariu and Katarina Srebotnik) as Schiavone had her right knee injured.
</item 18>

<item 19>
1999 Egger Tennis Festival – Doubles
The 1999 Egger Tennis Festival – Singles was the singles event of the twenty-ninth edition of the Egger Tennis Festival; a WTA Tier IV tournament and the second
most prestigious women's tennis tournament held in Austria.

 Laura Montalvo and Paola Suárez were the defending champions, but they didn't compete together this year.

 Montalvo played with Olga Lugina as the third seed, while Suárez teamed up with Virginia Ruano Pascual as the second seed.
</item 19>

<item 20>
Ernests Gulbis
Ernests Gulbis (] , born 30 August 1988, and nicknamed "The Gull" or "Ernie") is a Latvian professional tennis player.

 In 2008, Gulbis won his first ATP Tour doubles title at the U.S. Men's Clay Court Championships, teaming with Rainer Schüttler, and in 2010 won his first ATP
Tour singles title in the Delray Beach, defeating Ivo Karlović in the final.

 In total, Gulbis has 6 ATP titles to his name and has never lost a final.

 His best performance at a Grand Slam is reaching the semifinals of the 2014 French Open.

 He had previously reached the quarterfinals of the 2008 French Open.

 Gulbis' career-high singles ranking is world No. 10, making him the only Latvian tennis player ever to be ranked inside the top 10 in ATP Singles Ranking.

 He achieved this in June 2014.
</item 20>
=== END ITEM id=ad3bbf5359aa8c42 ===

=== ITEM id=86375aed1b0cb149 ===
Gold sentences and facts:
Sentence 0:  The trains were built between 1994 and 2009 – for the most part by Talbot, part of Bombardier Inc., with some railcars built by De Dietrich.
  Fact 0.0: The trains were built between 1994 and 2009.
  Fact 0.1: The trains were built for the most part by Talbot.
  Fact 0.2: Talbot is part of Bombardier Inc.
  Fact 0.3: Some railcars were built by De Dietrich.
Sentence 1: Bombardier Inc. (] ) is a multinational aerospace and transportation company based in Montreal, Quebec, Canada.
  Fact 1.0: Bombardier Inc. is a multinational aerospace and transportation company.
  Fact 1.1: Bombardier Inc. is based in Montreal, Quebec, Canada.

Retrieved items:
<item 1>
TOGO
TOGO (株式会社トーゴ , Kabushiki-gaisha Tōgo ) was a Japanese amusement ride company that built roller coasters, giant wheels, carousels, flumes, dark rides, sky
cycles and other amusement rides.
</item 1>

<item 2>
Marquette Transportation Company
The Marquette Transportation Company is a marine transportation company based in Paducah, Kentucky, United States.
</item 2>

<item 3>
NS VIRM
VIRM trains, full name Verlengd InterRegio Materieel ("Lengthened interregional rolling stock"), are a series of electric multiple unit (EMU) double-deck trains
operated by Nederlandse Spoorwegen or NS ("Dutch Railways"), the principal railway operator in the Netherlands.

 NS has 178 of these double-deckers – 98 four-carriage sets, and 80 six-carriage sets.

 The trains were built between 1994 and 2009 – for the most part by Talbot, part of Bombardier Inc., with some railcars built by De Dietrich.
</item 3>

<item 4>
Toland, Pennsylvania
Toland is less than 1/4 of a mile long, and it is located less than half a mile from the Appalachian trail crossing.

 The closest town is Mount Holly Springs, Pennsylvania located (3 miles north of Toland).

 The village is roughly 10 miles south of Carlisle, Pennsylvania, 7 miles south east of Boiling Springs, Pennsylvania, and 15 miles South of Gettysburg,
Pennsylvania.

 The only business in Toland is the Cherokee Campground formerly known as the Tagg Run Campground.

 The campground restaurant is now closed.

 Toland Mission is a small non-denominational church that can hold up to 74 persons.

 It was originally built by the owner of Beetem Lumber Company in Carlisle for the families of the community of Toland.

 A one-room school house near the church originally served the community, but it was converted to a home when residents' children were transported to a township
school.

 Local people in Toland usually travel to the town of Mount Holly Springs for necessities such as gas, food, and toiletries.
</item 4>

<item 5>
Volvo Halifax Assembly
The Volvo Halifax Assembly Plant located in Halifax, Nova Scotia was opened on 11 June 1963 by Prince Bertil.

 It was the first assembly plant Volvo opened outside of Sweden and the first non-domestic auto plant in North America.

 Volvo decided to open to the plant to bypass hefty North American import tariffs on foreign goods and to capitalize on the newly signed Canadian/American Auto
Pact.

 The plant was operated by Volvo Canada Limited (now Volvo Cars of Canada Corporation) in Toronto, Ontario and bridged the gap between Volvo of North America
(Rockleigh, New Jersey), Volvo headquarters and the flagship Torslanda plant in Gothenburg.
</item 5>

<item 6>
Low Transit Industries
Low Transit Industries was an independent record label founded in Melbourne, Australia in 1999 by Darren Smallman (BATTLE WORLDWIDE) and Simon Baird.

 The label toured and released bands across the world until 2010 when the partners closed operations due to Darren Smallman moving to the UK where he now runs
BATTLE WORLDWIDE which is a record label, book publisher, music publisher and PR services company.
</item 6>

<item 7>
Northern Transportation Company
Northern Transportation Company Limited (NTCL) is a marine transportation company in the Canadian and American Arctic owned by Norterra, a holding company that
is owned by the Inuvialuit of the Northwest Territories.

 While primarily a marine freight hauler on Canadian rivers, like the Mackenzie and the Hay and along the Arctic coast of Canada, they are also a petroleum
wholesaler.

 Its head office is now in the town of Hay River, Northwest Territories.

 Today, it primarily utilizes tugs and barges.
</item 7>

<item 8>
Bombardier Inc.
Bombardier Inc. (] ) is a multinational aerospace and transportation company based in Montreal, Quebec, Canada.

 Starting as a maker of snow machines or snowmobiles, over the years it has grown into a large manufacturer of regional airliners, business jets, mass
transportation equipment, and recreational equipment, and a provider of financial services.
</item 8>

<item 9>
LSO (company)
LSO, formerly Lone Star Overnight, is a regional shipping carrier that focuses on overnight delivery, utilizing both air and ground transportation, to every
address in Texas, southeastern New Mexico and all major metro markets in Oklahoma, Louisiana, Arkansas, Alabama & Tennessee, plus the country of Mexico.

 Headquartered in Austin, Texas, LSO offers hundreds of drop box locations throughout its service area.

 Like its competitors, LSO’s brand distinguishes itself with a signature shade of blue.
</item 9>

<item 10>
Raleigh Executive Jetport
Raleigh Exec: The Raleigh Executive Jetport @ Sanford-Lee County or Raleigh Exec Jetport at Sanford-Lee CountyFAA Airport Master Record for TTA (Form 5010 )
(ICAO: KTTA, FAA LID: TTA) is a public use airport located seven nautical miles (8 mi, 13 km) northeast of the central business district of Sanford, a city in
Lee County, North Carolina, United States.

 It is owned by the Sanford-Lee County Regional Airport Authority and was previously known as Sanford-Lee County Regional Airport.

 This airport is included in the National Plan of Integrated Airport Systems for 2011–2015, which categorized it as a "reliever airport" for Raleigh-Durham
International Airport.
</item 10>

<item 11>
Kitsap County Transportation Company
The Kitsap County Transportation Company was an important steamboat and ferry company that operated on Puget Sound.

 The company was founded in 1898 as the Hansen Transportation Company.
</item 11>

<item 12>
Transportation in Jacksonville, Florida
The Jacksonville transportation network includes ground, air, and sea options for passenger and freight transit.

 The Jacksonville Port Authority (Jaxport) operates the Port of Jacksonville, which includes container shipping facilities at "Blount Island Marine Terminal",
the "Talleyrand Marine Terminal" and the "Dames Point Marine Terminal".

 Jacksonville Aviation Authority managers Jacksonville International Airport in Northside, as well as several smaller airports.

 The Jacksonville Transportation Authority (JTA) operates bus, people mover, and park-n-ride services throughout the city and region.

 A major bus terminal at the intermodal Rosa Parks Transit Station serves as JTA's main transit hub.

 Various intercity bus companies terminate near Central Station.

 Amtrak operates passenger rail service to and from major cities throughout North America.

 The city is bisected by major highways, I-95 and I-10, I-295 creates a full beltway around the city.
</item 12>

<item 13>
Francis Tresham (game designer)
Francis Tresham is a United Kingdom-based board game designer who has been producing board games since the early 1970s.

 Tresham founded and ran games company Hartland Trefoil (founded 1971), a company well known for its "Civilization" board game, until its sale to MicroProse in
1997.

 His "1829" game was the first of the "18xx" board game series and some of his board games have inspired Sid Meier computer games such as "Railroad Tycoon".
</item 13>

<item 14>
List of SEPTA Rapid transit stations
The Southeastern Pennsylvania Transportation Authority contains two major rapid transit lines; The Market–Frankford Line and the Broad Street Line, both of
which were inherited from the former Philadelphia Transportation Company, and originally built by the Philadelphia Rapid Transit Company.

 Both lines are officially part of the City Transit Division.

 It also includes the Norristown High Speed Line (Route 100) an interurban commuter rail line between Norristown, Pennsylvania and Upper Darby, Pennsylvania,
originally owned by the Philadelphia and Western Railroad, then acquired by the Philadelphia Suburban Transportation Company, which itself was originally the
Philadelphia and West Chester Traction Company.
</item 14>

<item 15>
Merchants Transportation Company
The Merchants Transportation Company was a shipping firm that operated on Puget Sound from 1905 to 1929.

 This company should not be confused with the similarly named Merchants Transportation Company of Olympia, formed in 1874 and a completely separate firm.
</item 15>

<item 16>
Toland, Pennsylvania
Toland is an unincorporated community in Cumberland County, Pennsylvania, United States.

 The very small village is located on Pine Grove Road, east of Mountain Creek Campground.

 Michaux State Forest, the site of Laurel Lake, Fuller Lake and Pine Grove Furnace State Park lie a few miles to the west near the intersection of Pine Grove
Road and PA route 233.

 Toland has a mailing address of Gardners Pennsylvania, because the size of the community doesn't warrant a post-office, nor an official incorporated name.

 What is now a sand pit operation was originally a clay bank mining operation that was the reason for the location of the village of Toland.

 Less than 50 people reside in the close-knit community, which was built for the clay bank company workers in the first quarter of the 20th century.

 The original community of Toland, Pennsylvania consisted of 11 duplex houses, built side by side along Pine Grove Road, with less than 0.17 of an acre of land
to each.

 Additional homes have been built since.

 When the community was originally built there was only a common well with a hand pump for all of the families to draw from.
</item 16>

<item 17>
Transportation in Boston
The Boston transportation system includes roadway, subway, regional rail, air, and sea options for passenger and freight transit in Boston, Massachusetts.

 The Massachusetts Port Authority (Massport) operates the Port of Boston, which includes a container shipping facility in South Boston, and Logan International
Airport, in East Boston.

 The Massachusetts Bay Transportation Authority (MBTA) operates bus, subway, short distance rail, and water ferry passenger services throughout the city and
region.

 Amtrak operates passenger rail service to and from major northeastern cities.

 A major bus terminal at South Station is served by varied intercity bus companies.

 The city is bisected by major highways I-90 and I-93, the intersection of which has undergone a major renovation, nicknamed the Big Dig.
</item 17>

<item 18>
New York Transportation Company
The New York Transportation Company (originally New York Electrical Vehicle Transportation Company) was a company incorporated in New Jersey in 1899 as the 'New
York Electrical Vehicle Transportation Company' which changed its name to the "New York Transportation Company" in 1902 and was wound up in 1936.

 From 1922 it was controlled by the 'Fifth Avenue Bus Securities Corporation' which was incorporated in Delaware in 1922 which was controlled by The Omnibus
Corporation also incorporated in Delaware.
</item 18>

<item 19>
Transportation Building
The Transportation Building is a 44-story office building located at 225 Broadway on the corner of Barclay Street in the Civic Center neighborhood of Lower
Manhattan in New York City.

 It also carries the address 2-4 Barclay Street.

 It was built in 1927 and was designed by the architecture firm of York & Sawyer, in the Renaissance Revival style, using setbacks common to skyscrapers built
after the adoption of the 1916 Zoning Resolution.

 It sits across Barclay Street from the Woolworth Building.
</item 19>

<item 20>
Shaver Transportation Company
The Shaver Transportation Company is an inland water freight transportation company based in Portland, Oregon, United States.

 The company was founded in 1880 and played a major role in the development of freight transport in the Portland area and along the Columbia.
</item 20>
=== END ITEM id=86375aed1b0cb149 ===

=== ITEM id=73ba485331f34dc0 ===
Gold sentences and facts:
Sentence 0: Mauritz Stiller (17 July 1883 – 18 November 1928) was a Finnish-Swedish film director, best known for discovering Greta Garbo and bringing her to America.
  Fact 0.0: Mauritz Stiller was born on 17 July 1883.
  Fact 0.1: Mauritz Stiller died on 18 November 1928.
  Fact 0.2: Mauritz Stiller was a Finnish-Swedish film director.
  Fact 0.3: Mauritz Stiller was best known for discovering Greta Garbo.
  Fact 0.4: Mauritz Stiller brought Greta Garbo to America.
Sentence 1: Johannes Grenzfurthner (] ; born 1975 in Vienna) is an award-winning Austrian artist, filmmaker, writer, actor, curator, theatre director and lecturer.
  Fact 1.0: Johannes Grenzfurthner was born in 1975 in Vienna.
  Fact 1.1: Johannes Grenzfurthner is an award-winning Austrian artist.
  Fact 1.2: Johannes Grenzfurthner is an Austrian filmmaker.
  Fact 1.3: Johannes Grenzfurthner is an Austrian writer.
  Fact 1.4: Johannes Grenzfurthner is an Austrian actor.
  Fact 1.5: Johannes Grenzfurthner is an Austrian curator.
  Fact 1.6: Johannes Grenzfurthner is an Austrian theatre director.
  Fact 1.7: Johannes Grenzfurthner is an Austrian lecturer.

Retrieved items:
<item 1>
Traceroute (film)
Traceroute is a 2016 Austrian/American documentary film directed by Johannes Grenzfurthner.

 The autobiographical documentary and road movie deals with the history, politics and impact of nerd culture.

 Grenzfurthner calls his film a "personal journey into the uncharted depths of nerd culture, a realm full of dangers, creatures and more or less precarious
working conditions", an attempt to "chase the ghosts of nerddom's past, present and future."

 The film was co-produced by art group monochrom and Reisenbauer Film.

 It features music by Kasson Crooker, Hans Nieswandt, and many others.
</item 1>

<item 2>
Johannes Grenzfurthner
Johannes Grenzfurthner (] ; born 1975 in Vienna) is an award-winning Austrian artist, filmmaker, writer, actor, curator, theatre director and lecturer.

 He is known as the founder, conceptualist and artistic director of monochrom, an international art and theory group.

 Most of his artworks are labelled "monochrom".
</item 2>

<item 3>
The entries survey European films and music drama, 1913–1961. Swedish director Mauritz Stiller’s works include *The Blizzard* (a student saves his family
estate), *Erotikon* (a professor’s wife attracts suitors), and *The Saga of Gösta Berling*, Greta Garbo’s breakout film. Hungarian director Béla Gaál made
comedies including *The Dream Car*. Other highlights: *Triumph of the Will*, Riefenstahl’s
</item 3>

<item 4>
Stefan Ruzowitzky
Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
</item 4>

<item 5>
Ulrich Walter
Prof. Dr. Ulrich Hans Walter (born February 9, 1954) is a German physicist/engineer and a former DFVLR astronaut.
</item 5>

<item 6>
A collection of biographies covers German, Austrian, Czech, Argentine, Puerto Rican, and American figures: scientists, scholars, artists, diplomats, rulers, and
military leaders. Highlights include Franz Josef Och’s machine-translation career; Otto Struve’s astronomy; Maria Theresa and her namesake silver thaler;
Friedrich Schlegel’s Romanticism and linguistic work; and Hermann von Thile, Germany’s first foreign secretary. It also describes Nazi-era ranks, commanders,
propaganda and rocket programs
</item 6>

<item 7>
Soviet Unterzoegersdorf
Soviet Unterzoegersdorf (German: "Sowjet-Unterzögersdorf" ) is a fictitious country created by the art/technology/theory group monochrom.

 It is the "last existing appanage republic of the USSR", located inside the Republic of Austria.

 Unterzögersdorf is partially based on an existing village well-known to Johannes Grenzfurthner, the creator of the concept.

 As a kid and teenager, Grenzfurthner spent a lot of time at his grandparents' farm in the small village of Unterzögersdorf (a cadastral municipality of
Stockerau).

 His grandparents' stories about the Naziism, WWII and the Soviet occupation in allied-occupied Austria (1945-1955) form the inspirational basis of the
long-term project "Soviet Unterzoegersdorf".
</item 7>

<item 8>
Stefan Walz
Stefan Walz (born 1963) is a Swiss actor.

 His best known role is as Sigmund Jähn in the film "Good Bye, Lenin!

".
</item 8>

<item 9>
Devid Striesow
Devid Striesow (born 1 October 1973 in Bergen auf Rügen) is a German actor.

 He starred as "Sturmbannführer Herzog" (Bernhard Krüger) in Stefan Ruzowitzky's 2007 film "The Counterfeiters", which was awarded the Academy Award for Best
Foreign Language Film for that year.
</item 9>

<item 10>
Willi Forst
Willi Forst, born Wilhelm Anton Frohs (7 April 1903 – 11 August 1980) was an Austrian actor, screenwriter, film director, film producer and singer.

 As a debonair actor he was a darling of the German-speaking film audiences, as a director, one of the most significant makers of the Viennese period musical
melodramas and comedies of the 1930s known as "Wiener Filme".

 From the mid-1930s he also recorded many records, largely of sentimental Viennese songs, for the Odeon Records label owned by Carl Lindström AG.
</item 10>

<item 11>
Richard Genée
Franz Friedrich Richard Genée (February 7, 1823 – June 15, 1895) was a Prussian born Austrian librettist, playwright, and composer.

 He is most famous for the libretto of "Die Fledermaus", Johann Strauss II's most famous operetta.

 He co-wrote the libretto without having met top-billed librettist Karl Haffner, who constructed the new story based on a play by Henri Meilhac and Ludovic
Halévy, which was considered too shocking to perform outside Paris.

 Genée, however, wrote the operetta's actual text and drew nothing from Haffner beyond the names of the characters.
</item 11>

<item 12>
Ulf Merbold
Dr. Ulf Dietrich Merbold (born June 20, 1941) is the first West German citizen and second German native (after Sigmund Jähn) to have flown in space.

 He is also the first member of the European Space Agency Astronaut Corps to participate in a spaceflight mission and the first non-US citizen to reach orbit in
a US spacecraft.

 In 1983, he and Byron Lichtenberg became the first Payload Specialists to fly on the shuttle.
</item 12>

<item 13>
Mauritz Stiller
Mauritz Stiller (17 July 1883 – 18 November 1928) was a Finnish-Swedish film director, best known for discovering Greta Garbo and bringing her to America.
</item 13>

<item 14>
Jürgen Melzer
Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.

 He reached a career-high singles ranking of world No. 8 in April 2011, and a doubles ranking of world No. 6 in September 2010.

 He is a left-handed tennis player, but is right-handed in everyday life.

 He has a younger brother, Gerald Melzer, with whom he has played doubles in several tournaments.
</item 14>

<item 15>
The Inheritors (1998 film)
The Inheritors (original German title "Die Siebtelbauern" – "The Seventh-Part Farmers") is a 1998 Austrian-German film directed by Stefan Ruzowitzky.

 It stars Simon Schwarz and Sophie Rois and has won numerous awards.

 The film was selected as the Austrian entry for the Best Foreign Language Film at the 71st Academy Awards, but was not accepted as a nominee.
</item 15>

<item 16>
Austrian director-screenwriter Stefan Ruzowitzky made *The Inheritors* (1998), Austria’s unsuccessful Oscar submission, and *The Counterfeiters* (2007), a WWII
drama about Nazi forgery at Sachsenhausen that won the foreign-language-film Oscar; Devid Striesow played Bernhard Krüger. German director Wolfgang Becker is
known for *Good Bye, Lenin!* (2003), starring Daniel Brühl and Katrin Saß. Other entries
</item 16>

<item 17>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 17>

<item 18>
Operetta (film)
Operetta (German: Operette) is a 1940 musical film directed by Willi Forst and starring Forst, Maria Holst and Dora Komar.

 The film was made by Wien-Film, a Vienna-based company set up after Austria had been incorporated into Greater Germany following the 1938 Anschluss.

 It is the first film in director Willi Forst's "Viennese Trilogy" followed by "Vienna Blood" (1942) and "Viennese Girls" (1945).

 The film portrays the life of Franz Jauner (1832–1900), a leading musical figure in the city.

 It is both an operetta film and a Wiener Film.
</item 18>

<item 19>
Profiles span journalists, artists, politicians, scholars and public figures: Nikola Mladenov founded Macedonia’s respected Fokus and inspired an
investigative-journalism award; Johannes Grenzfurthner leads art group monochrom; François Genoud financed Nazi networks and Middle Eastern militants; Edmund de
Unger collected Islamic art; Adel Ferdosipour hosts Iran’s Navad; Hans Aschenborn painted African wildlife; Katarina Ivanovska models and acts. Nicolae
Titulescu
</item 19>

<item 20>
Wolfgang Becker
Wolfgang Becker (born 22 June 1954) is a German film director and writer.

 He is best known to the international audience for his work "Good Bye Lenin!

" (2003).
</item 20>
=== END ITEM id=73ba485331f34dc0 ===
