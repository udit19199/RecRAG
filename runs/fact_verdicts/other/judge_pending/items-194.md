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

=== ITEM id=d37139fce3bf3aaa ===
Gold sentences and facts:
Sentence 0: The current phrasing appears to have originated in the 1910 book Physics by Charles Riborg Mann and George Ransom Twiss . The question `` When a tree falls in a lonely forest , and no animal is near by to hear it , does it make a sound ? Why ? '' is posed along with many other questions to quiz readers on the contents of the chapter , and as such , is posed from a purely physical point of view .
  Fact 0.0: The current phrasing of the tree-falling question appears to have originated in the 1910 book Physics.
  Fact 0.1: The 1910 book Physics was written by Charles Riborg Mann and George Ransom Twiss.
  Fact 0.2: The question "When a tree falls in a lonely forest, and no animal is near by to hear it, does it make a sound? Why?" is posed along with many other questions to quiz readers on the contents of the chapter.
  Fact 0.3: The tree-falling question is posed from a purely physical point of view.
Sentence 1: Philosopher George Berkeley , in his work , A Treatise Concerning the Principles of Human Knowledge ( 1710 ) , proposes , `` But , say you , surely there is nothing easier than for me to imagine trees , for instance , in a park ( ... ) and nobody by to perceive them . ( ... ) The objects of sense exist only when they are perceived ; the trees therefore are in the garden ( ... ) no longer than while there is somebody by to perceive them . '' ( It is worth noting that the quote from section 45 is arguably a statement of an objection to Berkeley 's view , and not a proclamation of it . ) Nevertheless , Berkeley never actually wrote about the question .
  Fact 1.0: Philosopher George Berkeley wrote A Treatise Concerning the Principles of Human Knowledge, published in 1710.
  Fact 1.1: In A Treatise Concerning the Principles of Human Knowledge, Berkeley proposes a passage that begins "But, say you, surely there is nothing easier than for me to imagine trees, for instance, in a park ... and nobody by to perceive them."
  Fact 1.2: The passage quoted from Berkeley's treatise continues "The objects of sense exist only when they are perceived; the trees therefore are in the garden ... no longer than while there is somebody by to perceive them."
  Fact 1.3: The quote from section 45 of Berkeley's treatise is arguably a statement of an objection to Berkeley's view, not a proclamation of it.
  Fact 1.4: Berkeley never actually wrote about the tree-falling question.

Retrieved items:
<item 1>
If a tree falls in a forest
2.1 Hui - neng 's Flag 2.4. 2.2 Hui - neng Receives The Dharma 2.5 Hinduism 3 In popular culture 4 See also 5 References History ( edit ) Philosopher George
Berkeley , in his work , A Treatise Concerning the Principles of Human Knowledge ( 1710 ) , proposes , `` But , say you , surely there is nothing easier than
for me to imagine trees , for instance , in a park ( ... ) and nobody by to perceive them . ( ... ) The objects of sense exist only when they are perceived ;
the trees therefore are in the garden ( ... ) no longer than while there is somebody by to perceive them . '' ( It is worth noting that the quote from section
45 is arguably a statement of an objection to Berkeley 's view , and not a proclamation of it . ) Nevertheless , Berkeley never actually wrote about the
question . Some years later , a similar question is posed . It is unknown whether the source of this question is Berkeley or not .
</item 1>

<item 2>
If a tree falls in a forest
543 Jump up ^ Scientific American , April 5 , 1884 , pg 218 . Jump up ^ Mann , Charles Riborg and George Ransom Twiss . Physics . Scott , Foresman and Co. ,
1910 , p. 235 . ^ Jump up to : `` What is Philosophy ? -- Analysis '' , Plymouth State University , Philosophy Department Jump up ^ Bhaskar , R. ( 2008 ( 1975 )
) , A Realist Theory of Science , London : Verso , p. 21 . Jump up ^ Bhaskar , R. ( 2008 ( 1975 ) ) , A Realist Theory of Science , London : Verso , p. 13 .
Jump up ^ Marsh , D. ( 2002 ) , `` Marxism '' , in Marsh D. Stoker , G. ( Eds . ) , Theory and Methods in Political Science , Basingstoke : Palgrave Macmillan ,
p. 159 . Jump up ^ Marsh , D , & Furlong , P.
</item 2>

<item 3>
If a tree falls in a forest
If there be no ears to hear , there will be no sound . '' Albert Einstein is reported to have asked his fellow physicist and friend Niels Bohr , one of the
founding fathers of quantum mechanics , whether he realistically believed that ' the moon does not exist if nobody is looking at it . ' To this Bohr replied
that however hard he ( Einstein ) may try , he would not be able to prove that it does , thus giving the entire riddle the status of a kind of an infallible
conjecture -- one that can not be either proved or disproved . The current phrasing appears to have originated in the 1910 book Physics by Charles Riborg Mann
and George Ransom Twiss . The question `` When a tree falls in a lonely forest , and no animal is near by to hear it , does it make a sound ? Why ? '' is posed
along with many other questions to quiz readers on the contents of the chapter , and as such , is posed from a purely physical point of view . Metaphysics (
edit ) The possibility of unperceived existence ( edit ) Main article : George Berkeley Can something exist without being perceived ? -- e.g.
</item 3>

<item 4>
If a tree falls in a forest
The bright mirror also has no stand . Fundamentally there is not a single thing . Where could dust arise ? Later , master Hung - jen saw this stanza and
reaffirmed that he who had written it had indeed opened his mind 's eye . Finding it was Hui - neng , master Hung - jen then gave Hui - neng the secret dharma
teachings of their lineage , which Hui - neng says completely opened his mind , and gave the young Hui - neng the dharma robe and stick , symbolizing his status
as Patriarch of the lineage . Hung - jen told Hui - neng that he must then flee the monastery for fear of Shen - hsui and his followers killing Hui - neng . Hui
- neng did as he was told and then later returned from living with some hunters to become The Sixth Patriarch and pass on The Dharma in such forms as The Sutra
Spoken by The Sixth Patriarch .
</item 4>

<item 5>
If a tree falls in a forest
In social science , this has made his approach popular amongst contemporary Marxists -- notably Alex Callinicos -- who postulate the existence of real social
forces and structures which might not always be observable . The dissimilarity between sensation and reality ( edit ) Main article : Qualia What is the
difference between what something is , and how it appears ? -- e.g. , `` sound is the variation of pressure that propagates through matter as a wave '' Perhaps
the most important topic the riddle offers is the division between perception of an object and how an object really is . If a tree exists outside of perception
then there is no way for us to know that the tree exists . So then , what do we mean by ' existence ' , what is the difference between perception and reality ?
Also , people may also say , if the tree exists outside of perception ( as common sense would dictate ) , then it will produce sound waves . However , these
sound waves will not actually sound like anything . Sound as it is mechanically understood will occur , but sound as it is understood by sensation will not
occur .
</item 5>

<item 6>
If a tree falls in a forest
Hui - neng also started the Sudden School which taught that Mind is realized instantaneously while Shen - hsui started the Gradual School which taught , similar
to his stanza above , a sort of dust - wiping meditation . Zen today embodies Hui - neng 's Sudden School style , particularly with Satori . Hinduism ( edit )
The ancient Hindu texts , the Vedas and the Puranas , have defined several theories of creation -- one of them being the ' Drishti - srishti - vada ' ( Drishti
= Sight , Srishti = Universe , Vada = Theory ) , which puts forth the argument that the universe , or that which is seen , arises only after the seer , and has
no independent existence apart from the seer . The very name of the theory is derived from the order of precedence of sight and the seen -- first there is sight
( ' Drishti ' ) and then there is the seen ( ' Srishti ' ) . The famous 20th century Tamil saint Sri Ramana Maharshi , also made numerous references to the
world being only a concept in the mind .
</item 6>

<item 7>
Where the Red Fern Grows
As he tries to call them off , they look at him sadly and he cuts the tree down , which takes him two days and costs him blistered hands . In the end , when he
's about to give up his effort , Billy offers a short prayer for strength to continue . A strong wind starts to blow and the tree falls . Old Dan and Little Ann
take the raccoon down . Billy , Old Dan , and Little Ann go hunting almost every night and become well - known in the Ozarks . Billy and his grandfather make a
bet with Rubin and Rainie Pritchard that Old Dan and Little Ann can tree the `` ghost coon '' . It leads them on a long , complicated hunt , and Rubin and
Rainie want to give up . When they finally have it treed , Billy refuses to kill it . Rubin then orders his dog , Old Blue , to attack Old Dan , who is smaller
; and Rubin starts to beat Billy . Little Ann helps Old Dan , and together they injure Old Blue ; Rubin runs to attack them with an axe , but he trips , falls
on it and kills himself .
</item 7>

<item 8>
If a tree falls in a forest
-- e.g. `` is sound only sound if a person hears it ? '' The most immediate philosophical topic that the riddle introduces involves the existence of the tree (
and the sound it produces ) outside of human perception . If no one is around to see , hear , touch or smell the tree , how could it be said to exist ? What is
it to say that it exists when such an existence is unknown ? Of course , from a scientific viewpoint , it exists . It is human beings that are able to perceive
it . George Berkeley in the 18th century developed subjective idealism , a metaphysical theory to respond to these questions , coined famously as `` to be is to
be perceived '' . Today meta - physicists are split . According to substance theory , a substance is distinct from its properties , while according to bundle
theory , an object is merely its sense data . The definition of sound , simplified , is a hearable noise . The tree will make a sound , even if nobody heard it
. The definition states that sound is a hearable noise . So the tree could have been heard , though nobody was around to do so .
</item 8>

<item 9>
If a tree falls in a forest
So then , how is it known that ' sound as it is mechanically understood ' will occur if that sound is not perceived ? Buddhist perspectives ( edit ) Tibetan (
edit ) from The Thirty - Seven Bodhisattva Practices by Ngulchu Thogme Zangpo , `` 22 Appearances are one 's own mind . From the beginning , mind 's nature is
free from the extremes of elaboration . Knowing this , not to engage the mind in subject - object duality is the bodhisattva 's practice . '' Zen ( edit ) Hui -
neng 's flag ( edit ) There is a well - known story of Hui - neng , a well - respected Buddhist monk who later became known as the founder of the Zen school ,
who one day happened to be passing by two monks . `` Two monks were arguing about the temple flag waving in the wind . One said , `` The flag moves . '' The
other said , `` The wind moves . '' They argued back and forth but could not agree . The Sixth Ancestor said , `` Gentlemen !
</item 9>

<item 10>
If a tree falls in a forest
So the tree could have been heard , though nobody was around to do so . Knowledge of the unobserved world ( edit ) Main article : Observer - expectancy effect
Can we assume the unobserved world functions the same as the observed world ? -- e.g. , `` does observation affect outcome ? '' A similar question does not
involve whether or not an unobserved event occurs predictably , like it occurs when it is observed . The anthropic principle suggests that the observer , just
in its existence , may impose on the reality observed . However , most people , as well as scientists , assume that the observer does n't change whether the
tree - fall causes a sound or not , but this is an impossible claim to prove . However , many scientists would argue as follows , `` A truly unobserved event is
one which realises no effect ( imparts no information ) on any other ( where ' other ' might be e.g. , human , sound - recorder or rock ) , it therefore can
have no legacy in the present ( or ongoing ) wider physical universe .
</item 10>

<item 11>
If a tree falls in a forest
If a tree falls in a forest - wikipedia If a tree falls in a forest Jump to : navigation , search For the 2011 documentary , see If a Tree Falls : A Story of
the Earth Liberation Front . A fallen tree in a forest `` If a tree falls in a forest and no one is around to hear it , does it make a sound ? '' is a
philosophical thought experiment that raises questions regarding observation and perception . Contents ( hide ) 1 History 2 Metaphysics 2.1 The possibility of
unperceived existence 2.2 Knowledge of the unobserved world 2.3 The dissimilarity between sensation and reality 2.4 Buddhist perspectives 2.4. 1 Tibetan 2.4. 2
Zen 2.4. 2.1 Hui - neng 's Flag 2.4.
</item 11>

<item 12>
If a tree falls in a forest
It is unknown whether the source of this question is Berkeley or not . In June 1883 in the magazine The Chautauquan , the question was put , `` If a tree were
to fall on an island where there were no human beings would there be any sound ? '' They then went on to answer the query with , `` No . Sound is the sensation
excited in the ear when the air or other medium is set in motion . '' This seems to imply that the question is posed not from a philosophical viewpoint , but
from a purely scientific one . The magazine Scientific American corroborated the technical aspect of this question , while leaving out the philosophic side , a
year later when they asked the question slightly reworded , `` If a tree were to fall on an uninhabited island , would there be any sound ? '' And gave a more
technical answer , `` Sound is vibration , transmitted to our senses through the mechanism of the ear , and recognized as sound only at our nerve centers . The
falling of the tree or any other disturbance will produce vibration of the air . If there be no ears to hear , there will be no sound . ''
</item 12>

<item 13>
If a tree falls in a forest
155 -- 158 . Jump up ^ Watts 1962 , pp. 111 -- 113 Jump up ^ A Buddhist Bible , `` Sutra Spoken by The Sixth Patriarch '' Retrieved from ``
https://en.wikipedia.org/w/index.php?title=If_a_tree_falls_in_a_forest&oldid=812540716 '' Categories : Fictional trees Riddles Philosophical problems Thought
experiments in philosophy of mind Talk Contents About Wikipedia Español فارسی עברית Македонски Nederlands Português Русский Svenska ไทย 中文 Edit links This page
was last edited on 28 November 2017 , at 12 : 14 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 13>

<item 14>
Stopping by Woods on a Snowy Evening
The poem is written in iambic tetrameter in the Rubaiyat stanza created by Edward Fitzgerald . Each verse ( save the last ) follows an a-a-b-a rhyming scheme ,
with the following verse 's a 's rhyming with that verse 's b , which is a chain rhyme ( another example is the terza rima used in Dante 's Inferno . ) Overall
, the rhyme scheme is AABA - BBCB - CCDC - DDDD . The text of the poem describes the thoughts of a lone rider ( the speaker ) , pausing at night in his travel
to watch snow falling in the woods . It ends with him reminding himself that , despite the loveliness of the view , `` I have promises to keep , / And miles to
go before I sleep . '' Use in eulogies ( edit ) In the early morning of November 23 , 1963 , Sid Davis of Westinghouse Broadcasting reported the arrival of
President John F. Kennedy 's casket to the White House .
</item 14>

<item 15>
Stopping by Woods on a Snowy Evening
London : Oxford University Press . p. 181 . ISBN 0 - 19 - 502216 - 5 . In fact , the woods are not , as the Lathem edition would have it ( with its obtuse
emendation of a comma after the second adjective in line 13 ) , merely ' lovely , dark , and deep . ' Rather , as Frost in all the editions he supervised
intended , they are ' lovely , ( i.e. ) dark and deep ' ; the loveliness thereby partakes of the depth and darkness which make the woods so ominous . Jump up ^
`` My Brush with History - `` We Heard the Shots ... '' : Aboard the Press Bus in Dallas 40 Years Ago '' ( PDF ) . Archived from the original on 26 September
2012 . Retrieved 2013 - 06 - 30 . CS1 maint : BOT : original - url status unknown ( link ) Jump up ^ Davis , Sid ; Bennett , Susan ; Trost , Catherine ' Cathy '
; Rather , Daniel ' Dan ' Irvin Jr ( 2004 ) . `` Return To The White House '' .
</item 15>

<item 16>
If a tree falls in a forest
Washington - state - based wilderness conservatory Northwest Trek used a shortened form of the quote in its mid-1970s television advertisement , as such : ``
There is no sound unless someone is there to see it or hear it . Experience it at Northwest Trek . '' See also ( edit ) Counterfactual definiteness Descartes '
dream argument Epistemology Object ( philosophy ) Observer effect ( physics ) Kōan Ontology Schrödinger 's cat Principle of locality References ( edit ) Jump up
^ A Treatise Concerning the Principles of Human Knowledge , 1734 . section 23 . Jump up ^ A Treatise Concerning the Principles of Human Knowledge , 1734 .
section 45 . Jump up ^ Whether Berkeley thought objects continued to exist when unperceived by finite minds , and if so , in what manner , is the subject of
serious debate among Berkeley scholars . Jump up ^ The Chautauquan , June 1883 , Volume 3 , Issue 9 , p. 543 Jump up ^ Scientific American , April 5 , 1884 , pg
218 .
</item 16>

<item 17>
If a tree falls in a forest
It may then be recognized that the unobserved event was absolutely identical to an event which did not occur at all . '' ( this apparent quote has no
attribution or reference and none can be found online with reasonable effort ) . Of course , the fact that the tree is known to have changed state from '
upright ' to ' fallen ' implies that the event must be observed to ask the question at all -- even if only by the supposed deaf onlooker . The British
philosopher of science Roy Bhaskar , credited with developing critical realism has argued , in apparent reference to this riddle , that : If men ceased to exist
sound would continue to travel and heavy bodies to fall to the earth in exactly the same way , though ex hypothesi there would be no - one to know it This
existence of an unobserved real is integral to Bhaskar 's ontology , which contends ( in opposition to the various strains of positivism which have dominated
both natural and social science in the twentieth century ) that ' real structures exist independently of and are often out of phase with the actual patterns of
events ' .
</item 17>

<item 18>
If a tree falls in a forest
The Sixth Ancestor said , `` Gentlemen ! It is not the wind that moves ; it is not the flag that moves ; it is your mind that moves . '' The two monks were
struck with awe . '' - The Mumonkan Case 29 , translation by Robert Aitken Hui - neng receives the dharma ( edit ) One day the monks at Huang - mei monastery
were instructed to write a stanza in order that their master Hung - jen might decide who would inherit the dharma throne . All of the monks assumed that a
certain senior disciple Shen - hsui would win and thus did n't even bother writing stanzas . Shen - hsui assumed he would win too , and wrote the following
stanza on the monastery wall : The body is a Bodhi tree , the mind a standing mirror bright . At all times polish it diligently , and let no dust alight . Due
to the danger surrounding him if he were to openly challenge the senior monk Shen - hsui , Hui - neng went out one night while it was completely dark and wrote
the following stanza in secret : Bodhi originally has no tree .
</item 18>

<item 19>
If a tree falls in a forest
`` The mind is like akasa ( space ) . Just as there are the objects in the akasa , so there are thoughts in the mind . The akasa is the counterpart of the mind
and objects are of thought . One can not hope to measure the universe and study the phenomena . It is impossible . For the objects are mental creations ... The
universe is only an object created by the mind and has its being in the mind . '' ( Talks with Sri Ramana Maharshi , pp. 478 -- 479 ) . `` The shrutis ( a
subdivision of the Vedas ) and the sages say that the objects are only mental creations . They have no substantive being . Investigate the matter and ascertain
the truth of the statement . The result will be the conclusion that the objective world is in the subjective consciousness . '' ( TWSRM , p. 479 ) . In popular
culture ( edit ) Canadian songwriter , social activist and environmentalist Bruce Cockburn poses the question in the chorus of his 1989 song `` If a Tree Falls
'' and frames it with his lyrics as a pressing question regarding the cause and effect of deforestation .
</item 19>

<item 20>
If a tree falls in a forest
159 . Jump up ^ Marsh , D , & Furlong , P. ( 2002 ) , `` Ontology and Epistemology in Political Science '' , in Marsh D. Stoker , G. ( Eds . ) , Theory and
Methods in Political Science , Basingstoke : Palgrave Macmillan , p. 31 . Jump up ^ Callinicos , A. ( 2006 ) , The Resources of Critique , Cambridge : Polity ,
pp. 155 -- 158 . Jump up ^ Watts 1962 , pp.
</item 20>
=== END ITEM id=d37139fce3bf3aaa ===

=== ITEM id=9c4e71448c263b4c ===
Gold sentences and facts:
Sentence 0: The Proud Family is a soundtrack album for the show of the same name . A combination of both original tunes by the characters in the show , popular hits by popular music artists such as Alicia Keys , Jhené Aiko , India Arie , and Solange Knowles & Destiny 's Child ( who perform the theme song ) , and classic soul music from artists such as Aretha Franklin and The O'Jays .
  Fact 0.0: The Proud Family is a soundtrack album.
  Fact 0.1: The Proud Family soundtrack album is for the show of the same name.
  Fact 0.2: The album combines original tunes by the characters in the show.
  Fact 0.3: The album combines popular hits by popular music artists such as Alicia Keys, Jhené Aiko, India Arie, and Solange Knowles & Destiny's Child.
  Fact 0.4: Solange Knowles & Destiny's Child perform the theme song.
  Fact 0.5: The album combines classic soul music from artists such as Aretha Franklin and The O'Jays.

Retrieved items:
<item 1>
The Partridge Family
wikipedia.org/w/index.php?title=The_Partridge_Family&oldid=837155910 '' Categories : The Partridge Family 1970 American television series debuts 1974 American
television series endings 1970s American sitcoms American Broadcasting Company network shows American television sitcoms Bell Records artists English - language
television programs Fictional families Fictional musical groups Musical television series Television series based on singers and musicians Television series by
Sony Pictures Television Television shows set in California Television series about families Television programs adapted into comics Hidden categories : Use mdy
dates from October 2012 Articles needing additional references from May 2016 All articles needing additional references Articles containing potentially dated
statements from January 2011 All articles containing potentially dated statements Wikipedia articles with MusicBrainz identifiers Talk Contents About Wikipedia
Wikiquote Deutsch Español فارسی Français Italiano Nederlands 日本 語 Norsk nynorsk Português Русский Simple English Srpskohrvatski / српскохрватски Svenska 4 more
Edit links This page was last edited on 19 April 2018 , at 02 : 06 .
</item 1>

<item 2>
The Partridge Family
The shows often contrast suburban life with the adventures of a show - business family on the road . After the first season , more of the show 's action takes
place in their hometown than on tour . History ( edit ) This section needs additional citations for verification . Please help improve this article by adding
citations to reliable sources . Unsourced material may be challenged and removed . ( May 2016 ) ( Learn how and when to remove this template message ) Created
for television by Bernard Slade , the series ' executive producer was Bob Claver . The show was inspired by and loosely based on The Cowsills , a family pop
music group that was famous in the late 1960s . In the show 's early development , the Cowsill children were considered by the producers , but because the
Cowsills were not trained actors and were too old for the roles as scripted , Slade and Claver abandoned that idea . Shirley Jones had already been signed as
mother Shirley Partridge and star of the show . The pilot was filmed in December 1969 . This unaired pilot differs from the pilot broadcast in 1970 .
</item 2>

<item 3>
(You Gotta) Fight for Your Right (To Party!)
The short also features a wide number of cameo appearances , including Stanley Tucci , Susan Sarandon , Steve Buscemi , Alicia Silverstone , Laura Dern ,
Shannyn Sossamon , Kirsten Dunst , Ted Danson , Rashida Jones , Jason Schwartzman , Rainn Wilson , Amy Poehler , Mary Steenburgen , Will Arnett , Adam Scott ,
Chloë Sevigny , Maya Rudolph , David Cross , Orlando Bloom , Martin Starr , and the actual Mike D , Ad - Rock , and MCA . Many of the listed people only appear
for a few seconds . Although the song itself is not performed , it can be heard at the beginning of the short . Remake versions ( edit ) Singer / songwriter
Cara Quici sampled the song and added new lyrics for her 2013 song `` Fight '' personally approved by Rick Rubin and licensed by Sony ATV and Universal Music
Group . The `` Fight '' video by Cara Quici features a cameo by Dennis Rodman . Accolades ( edit ) Year Publisher Country Accolade Rank 1986 The Village Voice
United States `` Singles of the Year '' ( 25 )
</item 3>

<item 4>
The Proud Family (soundtrack)
The Proud Family ( soundtrack ) - Wikipedia The Proud Family ( soundtrack ) Jump to : navigation , search This article does not cite any sources . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( December 2009 ) ( Learn how and when to
remove this template message ) The Proud Family Soundtrack album by Various Artists Released April 20 , 2004 August 16 , 2005 ( Re-release ) Genre Soul , hip
hop , hip hop soul Label Walt Disney The Proud Family is a soundtrack album for the show of the same name . A combination of both original tunes by the
characters in the show , popular hits by popular music artists such as Alicia Keys , Jhené Aiko , India Arie , and Solange Knowles & Destiny 's Child ( who
perform the theme song ) , and classic soul music from artists such as Aretha Franklin and The O'Jays . References ( edit ) This soundtrack - related article is
a stub . You can help Wikipedia by expanding it .
</item 4>

<item 5>
The Partridge Family
Tatum claimed that she had submitted a similar premise to Screen Gems prior to 1970 called Baker 's Half - Dozen . The matter was resolved out of court , with
Tatum receiving a reported $150,000 from Screen Gems . The Partridge Family , season 1 Cast and characters ( edit ) Shirley Jones as Shirley Partridge : vocals
, keyboard , tambourine , percussion David Cassidy as Keith Partridge : lead vocals , rhythm guitar , electric lead guitar , banjo Susan Dey as Laurie Partridge
: vocals , harmony , piano , Hammond organ , percussion Danny Bonaduce as Danny Partridge : vocals , bass guitar Jeremy Gelbwaks as Chris Partridge ( season 1 )
: vocals , drums Brian Forster as Chris Partridge ( seasons 2 -- 4 ) : vocals , drums Suzanne Crough as Tracy Partridge : tambourine , percussion Dave Madden as
Reuben Kincaid : band manager Ricky Segall as Ricky Stevens ( season 4 ) : singer Simone , the family 's pet dog ( season 1 only ) On the show 's soundtrack and
records , none of the actors actually played the indicated instruments , and only Jones and primarily Cassidy sang .
</item 5>

<item 6>
The Partridge Family
More than one song was used as the theme song . Season 1 episodes feature the song `` When We 're Singin ' '' , which was replaced in subsequent seasons with ``
C'mon Get Happy '' . `` Five of us , and Mom working all day , we knew we could help her if our music would pay , Danny got Reuben to sell our song , and it
really came together when Mom sang along ... '' ( from `` When We 're Singin ' '' ) Later , under Farrell 's direction , the new version had new lyrics sung to
the `` When We 're Singin ' '' tune . With the new chorus finalized , `` C'mon Get Happy '' showcased the new verse : `` We had a dream , we 'd go travelin '
together , We 'd spread a little lovin ' then we 'd keep movin ' on .
</item 6>

<item 7>
The Partridge Family
It ran from September 25 , 1970 , until March 23 , 1974 , on the ABC network as part of a Friday - night lineup , and had subsequent runs in syndication . The
family was loosely based on the real - life musical family The Cowsills , a popular band in the late 1960s and early 1970s . Contents ( hide ) 1 Premise 2
History 3 Cast and characters 3.1 Notable guest stars 4 Episodes 5 Production 5.1 Music 6 Broadcast history 6.1 Ratings 6.2 Syndication 7 Reception 7.1 Awards
and nominations 8 Media 8.1 Discography 8.2 Danny Bonaduce album 8.3 Animated spin - off 8.4 Board game 8.5 Comic books 8.6 Reunion special 8.7 Reunion on Danny
! 8.8 The New Partridge Family 8.9 DVD releases 9 See also 10 Notes 11 References 12 External links Premise ( edit ) The Partridge Family , season 1 .
</item 7>

<item 8>
Sing (2016 American film)
Despite an interruption by Judith , Ash sings her original rock song `` Set It All Free . '' Mike returns to the show and sings Frank Sinatra 's `` My Way . ''
Meena finally overcomes her fears and sings Stevie Wonder 's `` Do n't You Worry ' bout a Thing , '' which literally brings down the house . The show becomes a
success and impresses Nana , who was in the audience . Nana buys the lot and the theater is rebuilt and reopened . Voice cast ( edit ) Matthew McConaughey ,
Reese Witherspoon , Scarlett Johansson , Tori Kelly , Taron Egerton , and Nick Kroll at the film 's premiere at the Toronto International Film Festival .
Matthew McConaughey as Buster Moon , an optimistic koala who plans to save his theater from closure by holding a singing competition . Reese Witherspoon as
Rosita , a pig who gave up her teenage music dreams to become a devoted wife to Norman , and mother to their 25 piglets . Seth MacFarlane as Mike , an arrogant
street musician mouse with a big Frank Sinatra-esque voice .
</item 8>

<item 9>
The Partridge Family
The Partridge Family - wikipedia The Partridge Family Jump to : navigation , search The Partridge Family Genre Musical sitcom Created by Bernard Slade Starring
Shirley Jones David Cassidy Danny Bonaduce Susan Dey Suzanne Crough Jeremy Gelbwaks Dave Madden Brian Forster Theme music composer Diane Hilderbrand Danny
Janssen Wes Farrell Opening theme `` When We 're Singin ' '' ( 1970 -- 71 ) `` C'mon , Get Happy '' ( 1971 -- 74 ) Composer ( s ) George Duning Benny Golson
Warren Barker Hugo Montenegro Shorty Rogers Country of origin United States Original language ( s ) English No. of seasons No. of episodes 96 ( list of episodes
) Production Executive producer ( s ) Bob Claver Producer ( s ) William Bickley Paul Junger Witt Dale McRaven Larry Rosen Mel Swope Cinematography Fred Jackman
, Jr .
</item 9>

<item 10>
Sing (2016 American film)
Beck Bennett as Lance , a porcupine and Ash 's boyfriend . Jay Pharoah as Meena 's grandfather who pressures her to overcome her stage fright . Nick Offerman as
Norman , a pig and Rosita 's husband . Leslie Jones as Meena 's mother Rhea Perlman as Judith , a brown llama from the bank who warns Buster that his theater
will be repossessed if he does not pay . Laraine Newman as Meena 's grandmother Adam Buxton as Stan , a gorilla who is a member of Big Daddy 's gang . Brad
Morris as Baboon , whom Mike attacks for not donating more money to his street performances . Bill Farmer as News Reporter Dog , who documents Buster 's singing
competition . The voices of Rosita 's piglet children were provided by Oscar , Leo , Caspar , and Asa Jennings , the children of Garth Jennings , the film 's
writer and director . Jennings had directors Edgar Wright and Wes Anderson provide `` additional voices '' , continuing a tradition of the three friends
appearing in each other 's films .
</item 10>

<item 11>
You'll Never Find Another Love Like Mine
in which Lou Rawls himself sings it to Damon Wayans during a colonoscopy , That ' 70s Show ( 1998 -- 2006 ) , South Park ( 1997 -- ) , Two and a Half Men ( 2003
-- 2015 ) , and Psych ( 2006 -- 2014 ) . The song could also be heard in an episode of The Proud Family , where Lou Rawls sings and dances with Penny Proud . In
addition , it was performed by the singer in doll form in an Action League Now ! segment on KaBlam ! . The song `` If You Could Love Me '' by Edwyn Collins uses
many of the same chords , and has a similar sound . Rocco DiSpirito and Karina Smirnoff also danced the rumba to this song in week 2 of season 7 of Dancing with
the Stars .
</item 11>

<item 12>
NBC Sunday Night Football
A new Underwood - sung theme known as `` Oh , Sunday Night '' , which takes elements from her 2014 duet hit with Miranda Lambert , `` Somethin ' Bad '' ,
premiered with the opening game of the 2016 season on September 11 . For NBC 's coverage of Thursday Night Football , a capella group Pentatonix sings the
opening theme song called `` Weekend Go . '' The song is a reworked version of their original song `` Sing . '' NBC also used the `` TNF '' main theme music
called `` Ca n't Hold Us Down , '' performed by members of the Broadway orchestra for Hamilton . Show opening ( edit ) The song is at the centerpiece of the
opening montage , which has changed several times over the years . Underwood 's music has always played in the background over the official welcome after the
opening is completed and the teams take the field . 2006 ( edit ) For the first season , Pink appeared to sing from the top of a skyscraper as a helicopter
zoomed down on a city skyline with enlarged players Shaun Alexander , LaDainian Tomlinson and Tom Brady and the field , the results of computer - generated
imagery .
</item 12>

<item 13>
The Partridge Family
L-R : Shirley Jones , Jeremy Gelbwaks , Suzanne Crough , Susan Dey , Danny Bonaduce and David Cassidy In the pilot episode , a group of musical siblings in the
fictitious city of San Pueblo , California ( said to be `` 40 miles from Napa County '' in episode 24 , A Partridge By Any Other Name ) convinces their widowed
mother , bank teller Shirley Partridge , to help them out by singing as they record a pop song in their garage . Through the efforts of precocious 10 - year -
old Danny they find a manager , Reuben Kincaid , who helps make the song a Top 40 hit . After more persuading , Shirley agrees that the family can go on tour .
They acquire an old school bus , a 1957 Chevrolet Series 6800 Superior , for touring , paint it with Mondrian - inspired patterns , and head to Las Vegas ,
Nevada for their first live gig at Caesars Palace . Subsequent episodes usually feature the band performing in various venues or in their garage . The shows
often contrast suburban life with the adventures of a show - business family on the road .
</item 13>

<item 14>
NBC Sunday Night Football
Singer Pink sang the theme song for the broadcast in 2006 , a reworking of the Joan Jett song `` I Hate Myself for Loving You '' retitled `` Waiting All Day for
Sunday Night '' . Several alternative versions were used throughout the season , substituting different lyrics when appropriate ( such as `` Waiting All Year
For Opening Night '' ) . In 2007 , country singer Faith Hill replaced Pink as the singer of the opening theme , and a new arrangement of the Joan Jett song
coincided with her debut . The Faith Hill intro , in particular , was not without criticism and parody . The intro was lampooned in the October 9 , 2010 episode
of Saturday Night Live , with host Jane Lynch as Hill ( with Jason Sudeikis as Al Michaels and Bill Hader as Cris Collinsworth ) . In the 30 Rock episode ``
Season 4 '' , the character of Jenna Maroney ( Jane Krakowski ) sings what appears to be an allusion to the Faith Hill intro for NBC 's fictional Tennis Night
in America program .
</item 14>

<item 15>
The Proud Family (soundtrack)
You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=The_Proud_Family_(soundtrack)&oldid=638462881 ''
Categories : Television animation soundtracks 2004 soundtracks Hip hop soundtracks Soul soundtracks Walt Disney Records soundtracks Soundtrack stubs Hidden
categories : Articles lacking sources from December 2009 All articles lacking sources Articles with hAudio microformats Music infoboxes with deprecated
parameters All stub articles Talk About Wikipedia Add links This page was last edited on 17 December 2014 , at 07 : 09 . Text is available under the Creative
Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a
registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 15>

<item 16>
The Partridge Family
Episodes ( edit ) Main article : List of The Partridge Family episodes Shirley Jones and Ricky Segall , season 4 Production ( edit ) At the end of the first
season , Jeremy Gelbwaks ' family moved out of the Los Angeles area , and the part of Chris was recast with actor Brian Forster . According to David Cassidy ,
Gelbwaks `` had a personality conflict with every person in the cast and the producers '' and especially did not get along with Cassidy or Bonaduce . A dog
named Simone was featured in the first season , but it was phased out during the second season . At the beginning of the fourth season , a four - year - old
neighbor , Ricky Stevens ( Ricky Segall ) , was featured and would sing a children 's song during each episode , but the character was dropped mid-season .
Music ( edit ) Music recorded for the pilot episode was produced by Monkees ' producer Shorty Rogers . Songs for the ongoing series were recorded by music
producer Wes Farrell . The Partridge Family songs heard in the show , and on the several Partridge Family singles and albums , were not performed as seen on -
screen .
</item 16>

<item 17>
Yo Gabba Gabba!
( 2009 ) Yo Gabba Gabba ! ( 2010 ) Sesame Street ( 2011 ) Switched at Birth ( 2012 ) Bunheads ( 2013 ) The Fosters ( 2014 ) The Fosters ( 2015 ) Daniel Tiger 's
Neighborhood ( 2016 ) Speechless ( 2017 ) MusicBrainz : fd649d06 - c1bc - 4c95 - 8c48 - eb7b91726e65 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Yo_Gabba_Gabba!&oldid=837777521 '' Categories : 2007 American television series debuts 2000s American music
television series 2015 American television series endings 2010s American music television series American children 's musical television series English -
language television programs American television programs featuring anthropomorphic characters American television series with live action and animation
Television series by DHX Media Animated musical television series Nick Jr.
</item 17>

<item 18>
The Partridge Family
Actor David Cassidy sang lead on most of the records , and actor Shirley Jones can be heard on a few . But the other voices and all the instruments were
recorded by session musicians . The Partridge Family 's instrumental sound was provided by musicians informally known as The Wrecking Crew , who did many of the
pop hits of the day attributed to other performers . The actors pretended to play their instruments . None of the actors sang background ; they lip - synched to
recorded singing by The Love Generation , AKA The Ron Hicklin Singers , composed of brothers John and Tom Bahler , Jackie Ward ( who as Robin Ward had a # 14
hit `` Wonderful Summer '' on Dot Records in 1963 ) , and Ron Hicklin . Actor David Cassidy was originally to lip sync with the rest of the cast , but convinced
Farrell that he could sing and was allowed to join the studio ensemble as the lead singer . He and his step - mother , Shirley , are the only two show actors
allowed to sing for recording . The Partridge Family theme song , produced by Rogers , was shown over opening credits . More than one song was used as the theme
song .
</item 18>

<item 19>
The Partridge Family
True Hollywood Story , Biography and VH1 's Behind the Music . When the digital subchannel Antenna TV premiered in January 2011 , The Partridge Family became
one of its offerings through the network 's distribution agreement with Sony Pictures Television ( parent company and successor of series producer Screen Gems )
. Reception ( edit ) Awards and nominations ( edit ) Year Association Result 1971 Grammy Awards Best New Artist Nominated Golden Globe Awards Best TV Show --
Musical / Comedy Nominated 1972 Best TV Show -- Musical / Comedy Nominated 2003 TV Land Awards Quintessential Non-Traditional Family Nominated Hippest Fashion
Plate -- Male to David Cassidy Won Favorite Teen Dream -- Female to Susan Dey Won Irreplaceable Replacement for Brian Forster replacing Jeremy Gelbwaks
Nominated 2006 Favorite Singing Siblings Nominated The Most Irreplaceable Replacement for Brian Forster replacing Jeremy Gelbwaks Nominated 2007 Most Beautiful
Braces -- Susan Dey Nominated Media ( edit ) Discography ( edit ) Main article : The Partridge Family discography The Partridge Family was produced for ABC by
Screen Gems .
</item 19>

<item 20>
Sing (2016 American film)
With the lot repossessed by Judith , Buster , who had been living in his theater 's office desk , takes up residence at Eddie 's place ( his parents ' pool
house ) . Although the contestants ( besides Mike , who saw Buster as a fraud ) visit him and try to cheer him up , Buster is too despondent to listen to them .
He tries to start over by opening a car wash , using the same bucket that his father had used to earn money for Buster 's theater . When Meena goes to the
theater 's rubble lot and sings Leonard Cohen 's `` Hallelujah , '' Buster hears her and is inspired to reinstate the show without the prize money . They
perform on a makeshift stage on the lot in front of Rosita and Meena 's family members . As Rosita and Gunter perform Taylor Swift 's `` Shake It Off , '' more
animals are attracted to the scene as the show is broadcast on the news . Johnny 's rendition of Elton John 's `` I 'm Still Standing '' impresses his father ,
who then escapes from prison to reconcile with him .
</item 20>
=== END ITEM id=9c4e71448c263b4c ===

=== ITEM id=6f73927063627d6e ===
Gold sentences and facts:
Sentence 0: Nikolay Mitrofanovich Krylov (Russian: Никола́й Митрофа́нович Крыло́в , Ukrainian: Микола Митрофанович Крилов ) (29 November [O.S. 17 November] 1879 – May 11, 1955) was a Russian and Soviet mathematician known for works on interpolation, non-linear mechanics, and numerical methods for solving equations of mathematical physics.
  Fact 0.0: Nikolay Mitrofanovich Krylov was born on 29 November [O.S. 17 November] 1879.
  Fact 0.1: Nikolay Mitrofanovich Krylov died on May 11, 1955.
  Fact 0.2: Nikolay Mitrofanovich Krylov's Russian name is Николай Митрофанович Крылов.
  Fact 0.3: Nikolay Mitrofanovich Krylov's Ukrainian name is Микола Митрофанович Крилов.
  Fact 0.4: Nikolay Mitrofanovich Krylov was a Russian mathematician.
  Fact 0.5: Nikolay Mitrofanovich Krylov was a Soviet mathematician.
  Fact 0.6: Nikolay Mitrofanovich Krylov is known for works on interpolation.
  Fact 0.7: Nikolay Mitrofanovich Krylov is known for works on non-linear mechanics.
  Fact 0.8: Nikolay Mitrofanovich Krylov is known for works on numerical methods for solving equations of mathematical physics.
Sentence 1: Anatoly Timofeevich Fomenko (Russian: Анато́лий Тимофе́евич Фоме́нко ) (born 13 March 1945 in Stalino, USSR) is a Soviet and Russian mathematician, professor at Moscow State University, well known as a topologist, and a member of the Russian Academy of Sciences.
  Fact 1.0: Anatoly Timofeevich Fomenko's Russian name is Анатолий Тимофеевич Фоменко.
  Fact 1.1: Anatoly Timofeevich Fomenko was born on 13 March 1945 in Stalino, USSR.
  Fact 1.2: Anatoly Timofeevich Fomenko is a Soviet mathematician.
  Fact 1.3: Anatoly Timofeevich Fomenko is a Russian mathematician.
  Fact 1.4: Anatoly Timofeevich Fomenko is a professor at Moscow State University.
  Fact 1.5: Anatoly Timofeevich Fomenko is well known as a topologist.
  Fact 1.6: Anatoly Timofeevich Fomenko is a member of the Russian Academy of Sciences.

Retrieved items:
<item 1>
Nicolai V. Krylov
Nicolai Vladimirovich Krylov (Russian: Никола́й Влади́мирович Крыло́в ; born 5 June 1941) is a Russian mathematician specializing in partial differential
equations, particularly stochastic partial differential equations and diffusion processes.

 Krylov studied at Lomonosov University, where he in 1966 under E. B. Dynkin attained a doctoral candidate title (similar to a PhD) and in 1973 a Russian
doctoral degree (somewhat more prestigious than a PhD).

 He taught from 1966 to 1990 at the Lomonosov University and is since 1990 a professor at the University of Minnesota.

 At the beginning of his career (starting from 1963) he, in collaboration with Dynkin, worked on nonlinear stochastic control theory, making advances in the
study of convex, nonlinear partial equations of 2nd order ("i.e." Bellman equations), which were examined with stochastic methods.
</item 1>

<item 2>
Anatoly Lunacharsky
Anatoly Vasilyevich Lunacharsky (Russian: Анато́лий Васи́льевич Лунача́рский , , 23 November [O.S. 11 November] 1875 – 26 December 1933) was a Russian Marxist
revolutionary and the first Soviet People's Commissar of Education responsible for culture and education.

 He was active as an art critic and journalist throughout his career.
</item 2>

<item 3>
Aleksandr Ivanovsky
Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.

 Ivanovsky was awarded the Stalin Prize in 1941, for his work on the 1940 film "Musical Story".

 His 1944 operetta film "Silva" was one of the most popular releases in the Soviet Union that year.
</item 3>

<item 4>
Lev Kuleshov (1899–1970), Soviet filmmaker and theorist, pioneered Soviet montage, the Kuleshov effect, and creative geography. Hermann Brunn (1862–1939),
German mathematician, contributed to convex geometry and knot theory. Mercury’s 165-km Chaikovskij crater honors composer Pyotr Tchaikovsky; a 1970 Soviet
biopic about him earned two Oscar nominations. Søren Kierkegaard (
</item 4>

<item 5>
Nikolay Mitrofanovich Krylov
Nikolay Mitrofanovich Krylov (Russian: Никола́й Митрофа́нович Крыло́в , Ukrainian: Микола Митрофанович Крилов ) (29 November [O.S. 17 November] 1879 – May 11,
1955) was a Russian and Soviet mathematician known for works on interpolation, non-linear mechanics, and numerical methods for solving equations of mathematical
physics.
</item 5>

<item 6>
New Chronology (Fomenko)
The New Chronology is a pseudohistorical theory which argues that the conventional chronology of Middle Eastern and European history is fundamentally flawed,
and that events attributed to the civilizations of the Roman Empire, Ancient Greece and Ancient Egypt actually occurred during the Middle Ages, more than a
thousand years later.

 The central concepts of the New Chronology are derived from the ideas of Russian scholar Nikolai Morozov (1854–1946), although work by French scholar Jean
Hardouin (1646–1729) can be viewed as an earlier predecessor.

 However, the New Chronology is most commonly associated with Russian mathematician Anatoly Fomenko (born 1945), although published works on the subject are
actually a collaboration between Fomenko and several other mathematicians.

 The concept is most fully explained in "History: Fiction or Science?"

, originally published in Russian.
</item 6>

<item 7>
Pavel Iustinovich Marikovsky
Pavel Iustinovich Marikovsky (Russian: Павел Иустинович Мариковский ; July 28, 1912 – November 10, 2008) was a Russian entomologist, arachnologist, and popular
science author known for his research in ants and the insect fauna of Kazakhstan and Central Asia, as well as over 60 popular science books, which made him one
of the most popular science promoters of the former Soviet Union.

 His 1954 monograph "Tarantula and Karakurt" ("Тарантул и Каракурт ") is still used by zoologists, and his most popular general science books include "For the
Young Entomologist", "In Talas Alatau" and "Across the Semirechye".

 He served in the Great Patriotic War (the Eastern Front of World War II), earning several honors including Order of the Red Star, Order of the Patriotic War,
and Order of the Badge of Honour.
</item 7>

<item 8>
Anatoly Fomenko
Anatoly Timofeevich Fomenko (Russian: Анато́лий Тимофе́евич Фоме́нко ) (born 13 March 1945 in Stalino, USSR) is a Soviet and Russian mathematician, professor at
Moscow State University, well known as a topologist, and a member of the Russian Academy of Sciences.

 He is author of a pseudoscientific theory known as New Chronology.

 He is also a member of the Russian Academy of Natural Sciences (1991).
</item 8>

<item 9>
Alan Kamil
Alan C. "Al" Kamil is an American experimental psychologist.

 He is the Director, School of Biological Sciences and George Holmes Professor of Biological Sciences and Psychology at the University of Nebraska, Lincoln.

 Kamil's work focusses on the evolution of memory and adaptive specializations of learning in many animal species, especially the Clark's nutcracker and other
birds.

 Kamil has published peer reviewed articles on both theoretical aspects of comparative psychology and animal cognition, and on empirical studies of animal
learning and memory.

 In 2013 Kamil was honoured by the Comparative Cognition Society for his contributions to the study of animal cognition.
</item 9>

<item 10>
Martemyan Ryutin
Martemyan Nikitich Ryutin (Russian: Мартемья́н Ники́тич Рю́тин ) (1890–1937) was a Russian Marxist revolutionary, and a political functionary of the Russian
Communist Party.

 Ryutin is best remembered as the leader of a pro-peasant political faction organized against Soviet leader Joseph Stalin in the early 1930s and as the primary
author of a 200-page oppositional platform.

 Ryutin was arrested by the Soviet secret police, along with his co-thinkers, in what has come to be known as the Ryutin Affair.

 He was executed in January 1937 as part of the Yezhovshchina (Great Purge) conducted against political oppositionists and suspected economic "wreckers" and
spies.
</item 10>

<item 11>
Nikola Mladenov
Nikola Mladenov (Macedonian: Никола Младенов ; 10 March 1964 – 26 March 2013) was a Macedonian journalist, actor, founder and managing editor of the weekly
newspaper "Fokus", widely regarded as one of the most reputable journalists in Macedonia, who along with his colleagues from the newspaper "Mlad borec" is
considered to have laid the basis for the pluralistic principles in the Macedonian journalism.

 The "Award for best research story of the year – Nikola Mladenov", which is awarded by the Macedonian Institute for Media, is named after him.
</item 11>

<item 12>
Anatoly Maltsev
Anatoly Ivanovich Maltsev (also: Malcev, Mal'cev; Russian: Анато́лий Ива́нович Ма́льцев; 27 November N.S./14 November O.S. 1909, Moscow Governorate – 7 June
1967, Novosibirsk) was born in Misheronsky, near Moscow, and died in Novosibirsk, USSR.

 He was a mathematician noted for his work on the decidability of various algebraic groups. Malcev algebras (generalisations of Lie algebras) are named after
him.
</item 12>

<item 13>
Vladimir Arnold
Vladimir Igorevich Arnold (alternative spelling Arnol'd, Russian: Влади́мир И́горевич Арно́льд , 12 June 1937 – 3 June 2010) was a Soviet and Russian
mathematician.

 While he is best known for the Kolmogorov–Arnold–Moser theorem regarding the stability of integrable systems, he made important contributions in several areas
including dynamical systems theory, catastrophe theory, topology, algebraic geometry, symplectic geometry, differential equations, classical mechanics,
hydrodynamics and singularity theory, including posing the ADE classification problem, since his first main result—the solution of Hilbert's thirteenth problem
in 1957 at the age of 19.
</item 13>

<item 14>
The entries profile Russian and Soviet figures across science, arts, politics, and activism: entomologist and prolific author Pavel Marikovsky; film director
Aleksandr Ivanovsky; animator Vladimir Danilevich; actors and collectors Ekaterina and Vladimir Semenikhin; and actor Aleksei Petrenko. They also describe the
anti-tsarist Petrashevsky Circle and member Nikolay Speshnev, plus Marxist revolutionaries, thinkers, and officials including Bazarov, Bag
</item 14>

<item 15>
Elem Klimov
Elem Germanovich Klimov (Russian: Эле́м Ге́рманович Кли́мов ; 9 July 1933 – 26 October 2003) was a Soviet Russian film director.

 He studied at VGIK, and was married to film director Larisa Shepitko.

 Klimov is best known in the West for his final film, 1985's "Come and See" ("Иди и смотри"), which follows a teenage boy in German-occupied Belarus during the
German-Soviet War and is often considered one of the greatest war films ever made.

 He also directed dark comedies, children's movies, and historical pictures.
</item 15>

<item 16>
Dimitrije Đorđević (historian)
Đorđević was awarded his doctorate in 1962.

 In 1970, Đorđević took up a position as a Full Professor of History at the University of California, Santa Barbara, joining a strong faculty in European
History including Joachim Remak, Leonard Marsak, and C. Warren Hollister.

 He was elected a member of the Serbian Academy of Science and Arts in 1985.

 A popular undergraduate lecturer and graduate mentor at the University of California, Santa Barbara, in 1992 many of his former students contributed to his
"Festschrift" entitled "Scholar, Patriot, Mentor: Historical Essays in Honor of Dimitrije Djordjevic".

 In retirement, Đorđević published his autobiography, "Scars and Memory: Four Lives in One Lifetime", describing his World War II and post World War II
experiences.

 Professor Đorđević died in Santa Barbara on March 5, 2009.
</item 16>

<item 17>
Nicolai V. Krylov
Bellman equations), which were examined with stochastic methods.

 This led to the Evans-Krylov theory, for which he received with Lawrence C. Evans in 2004 the Leroy P. Steele Prize of the American Mathematical Society (for
work done simultaneously and independently by both Krylov and Evans).

 They proved the second order differentiability (Hölder continuity of the second derivative) of the solutions of convex, completely nonlinear, second order
elliptical partial differential equations and thus the existence of "classical solutions" (Theorem of Evans-Krylov).

 He was in 1978 at Helsinki and in 1986 at Berkeley an Invited Speaker for the ICM.

 He received the Humboldt Research Award in 2001.

 In 1993 he was elected a member of the American Academy of Arts and Sciences (1993).

 He should not be confused with the mathematician Nikolay M. Krylov.
</item 17>

<item 18>
Semyon Aranovich Gershgorin
Semyon Aronovich Gershgorin (August 24, 1901 – May 30, 1933) was a Soviet (born in Pruzhany, Belarus, Russian Empire) mathematician.

 He began as a student at the Petrograd Technological Institute in 1923, became a Professor in 1930, and was given an appointment at the Leningrad Mechanical
Engineering Institute in the same year.

 His contributions include the Gershgorin circle theorem.
</item 18>

<item 19>
Vladimir Semenikhin
Vladimir Anatolievich Semenikhin (born August 31, 1967) is a Russian businessman, philanthropist, art collector and honorary consul.

 Semenikhin is the president of the Ekaterina Cultural Foundation, Chairman of the board of directors at Stroyteks Group of companies and the Honorary Consul of
Kazakhstan in the Principality of Monaco.
</item 19>

<item 20>
Lev Kuleshov
Lev Vladimirovich Kuleshov (Russian: Лев Влади́мирович Кулешо́в ; 13 January [O.S. 1 January] 1899 – 29 March 1970) was a Russian and Soviet filmmaker and film
theorist, one of the founders of the world's first film school, the Moscow Film School.

 He was given the title People's Artist of the RSFSR in 1969.

 He was intimately involved in development of the style of film making known as Soviet montage, especially it's psychological underpinning, including the use of
editing and the cut to emotionally influence the audience, a principle known as the Kuleshov effect.

 He also developed the theory of creative geography, which is the use of the action around a cut to connect otherwise disparate settings into a cohesive
narrative.
</item 20>
=== END ITEM id=6f73927063627d6e ===
