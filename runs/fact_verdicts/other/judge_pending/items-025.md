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

=== ITEM id=7db47eef9db93da3 ===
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
-- e.g. `` is sound only sound if a person hears it ? '' The most immediate philosophical topic that the riddle introduces involves the existence of the tree (
and the sound it produces ) outside of human perception . If no one is around to see , hear , touch or smell the tree , how could it be said to exist ? What is
it to say that it exists when such an existence is unknown ? Of course , from a scientific viewpoint , it exists . It is human beings that are able to perceive
it . George Berkeley in the 18th century developed subjective idealism , a metaphysical theory to respond to these questions , coined famously as `` to be is to
be perceived '' . Today meta - physicists are split . According to substance theory , a substance is distinct from its properties , while according to bundle
theory , an object is merely its sense data . The definition of sound , simplified , is a hearable noise . The tree will make a sound , even if nobody heard it
. The definition states that sound is a hearable noise . So the tree could have been heard , though nobody was around to do so .
</item 1>

<item 2>
If a tree falls in a forest
If a tree falls in a forest - wikipedia If a tree falls in a forest Jump to : navigation , search For the 2011 documentary , see If a Tree Falls : A Story of
the Earth Liberation Front . A fallen tree in a forest `` If a tree falls in a forest and no one is around to hear it , does it make a sound ? '' is a
philosophical thought experiment that raises questions regarding observation and perception . Contents ( hide ) 1 History 2 Metaphysics 2.1 The possibility of
unperceived existence 2.2 Knowledge of the unobserved world 2.3 The dissimilarity between sensation and reality 2.4 Buddhist perspectives 2.4. 1 Tibetan 2.4. 2
Zen 2.4. 2.1 Hui - neng 's Flag 2.4.
</item 2>

<item 3>
If a tree falls in a forest
It may then be recognized that the unobserved event was absolutely identical to an event which did not occur at all . '' ( this apparent quote has no
attribution or reference and none can be found online with reasonable effort ) . Of course , the fact that the tree is known to have changed state from '
upright ' to ' fallen ' implies that the event must be observed to ask the question at all -- even if only by the supposed deaf onlooker . The British
philosopher of science Roy Bhaskar , credited with developing critical realism has argued , in apparent reference to this riddle , that : If men ceased to exist
sound would continue to travel and heavy bodies to fall to the earth in exactly the same way , though ex hypothesi there would be no - one to know it This
existence of an unobserved real is integral to Bhaskar 's ontology , which contends ( in opposition to the various strains of positivism which have dominated
both natural and social science in the twentieth century ) that ' real structures exist independently of and are often out of phase with the actual patterns of
events ' .
</item 3>

<item 4>
If a tree falls in a forest
In social science , this has made his approach popular amongst contemporary Marxists -- notably Alex Callinicos -- who postulate the existence of real social
forces and structures which might not always be observable . The dissimilarity between sensation and reality ( edit ) Main article : Qualia What is the
difference between what something is , and how it appears ? -- e.g. , `` sound is the variation of pressure that propagates through matter as a wave '' Perhaps
the most important topic the riddle offers is the division between perception of an object and how an object really is . If a tree exists outside of perception
then there is no way for us to know that the tree exists . So then , what do we mean by ' existence ' , what is the difference between perception and reality ?
Also , people may also say , if the tree exists outside of perception ( as common sense would dictate ) , then it will produce sound waves . However , these
sound waves will not actually sound like anything . Sound as it is mechanically understood will occur , but sound as it is understood by sensation will not
occur .
</item 4>

<item 5>
If a tree falls in a forest
It is unknown whether the source of this question is Berkeley or not . In June 1883 in the magazine The Chautauquan , the question was put , `` If a tree were
to fall on an island where there were no human beings would there be any sound ? '' They then went on to answer the query with , `` No . Sound is the sensation
excited in the ear when the air or other medium is set in motion . '' This seems to imply that the question is posed not from a philosophical viewpoint , but
from a purely scientific one . The magazine Scientific American corroborated the technical aspect of this question , while leaving out the philosophic side , a
year later when they asked the question slightly reworded , `` If a tree were to fall on an uninhabited island , would there be any sound ? '' And gave a more
technical answer , `` Sound is vibration , transmitted to our senses through the mechanism of the ear , and recognized as sound only at our nerve centers . The
falling of the tree or any other disturbance will produce vibration of the air . If there be no ears to hear , there will be no sound . ''
</item 5>

<item 6>
If a tree falls in a forest
2.1 Hui - neng 's Flag 2.4. 2.2 Hui - neng Receives The Dharma 2.5 Hinduism 3 In popular culture 4 See also 5 References History ( edit ) Philosopher George
Berkeley , in his work , A Treatise Concerning the Principles of Human Knowledge ( 1710 ) , proposes , `` But , say you , surely there is nothing easier than
for me to imagine trees , for instance , in a park ( ... ) and nobody by to perceive them . ( ... ) The objects of sense exist only when they are perceived ;
the trees therefore are in the garden ( ... ) no longer than while there is somebody by to perceive them . '' ( It is worth noting that the quote from section
45 is arguably a statement of an objection to Berkeley 's view , and not a proclamation of it . ) Nevertheless , Berkeley never actually wrote about the
question . Some years later , a similar question is posed . It is unknown whether the source of this question is Berkeley or not .
</item 6>

<item 7>
If a tree falls in a forest
The bright mirror also has no stand . Fundamentally there is not a single thing . Where could dust arise ? Later , master Hung - jen saw this stanza and
reaffirmed that he who had written it had indeed opened his mind 's eye . Finding it was Hui - neng , master Hung - jen then gave Hui - neng the secret dharma
teachings of their lineage , which Hui - neng says completely opened his mind , and gave the young Hui - neng the dharma robe and stick , symbolizing his status
as Patriarch of the lineage . Hung - jen told Hui - neng that he must then flee the monastery for fear of Shen - hsui and his followers killing Hui - neng . Hui
- neng did as he was told and then later returned from living with some hunters to become The Sixth Patriarch and pass on The Dharma in such forms as The Sutra
Spoken by The Sixth Patriarch .
</item 7>

<item 8>
If a tree falls in a forest
If there be no ears to hear , there will be no sound . '' Albert Einstein is reported to have asked his fellow physicist and friend Niels Bohr , one of the
founding fathers of quantum mechanics , whether he realistically believed that ' the moon does not exist if nobody is looking at it . ' To this Bohr replied
that however hard he ( Einstein ) may try , he would not be able to prove that it does , thus giving the entire riddle the status of a kind of an infallible
conjecture -- one that can not be either proved or disproved . The current phrasing appears to have originated in the 1910 book Physics by Charles Riborg Mann
and George Ransom Twiss . The question `` When a tree falls in a lonely forest , and no animal is near by to hear it , does it make a sound ? Why ? '' is posed
along with many other questions to quiz readers on the contents of the chapter , and as such , is posed from a purely physical point of view . Metaphysics (
edit ) The possibility of unperceived existence ( edit ) Main article : George Berkeley Can something exist without being perceived ? -- e.g.
</item 8>

<item 9>
If a tree falls in a forest
The Sixth Ancestor said , `` Gentlemen ! It is not the wind that moves ; it is not the flag that moves ; it is your mind that moves . '' The two monks were
struck with awe . '' - The Mumonkan Case 29 , translation by Robert Aitken Hui - neng receives the dharma ( edit ) One day the monks at Huang - mei monastery
were instructed to write a stanza in order that their master Hung - jen might decide who would inherit the dharma throne . All of the monks assumed that a
certain senior disciple Shen - hsui would win and thus did n't even bother writing stanzas . Shen - hsui assumed he would win too , and wrote the following
stanza on the monastery wall : The body is a Bodhi tree , the mind a standing mirror bright . At all times polish it diligently , and let no dust alight . Due
to the danger surrounding him if he were to openly challenge the senior monk Shen - hsui , Hui - neng went out one night while it was completely dark and wrote
the following stanza in secret : Bodhi originally has no tree .
</item 9>

<item 10>
If a tree falls in a forest
Washington - state - based wilderness conservatory Northwest Trek used a shortened form of the quote in its mid-1970s television advertisement , as such : ``
There is no sound unless someone is there to see it or hear it . Experience it at Northwest Trek . '' See also ( edit ) Counterfactual definiteness Descartes '
dream argument Epistemology Object ( philosophy ) Observer effect ( physics ) Kōan Ontology Schrödinger 's cat Principle of locality References ( edit ) Jump up
^ A Treatise Concerning the Principles of Human Knowledge , 1734 . section 23 . Jump up ^ A Treatise Concerning the Principles of Human Knowledge , 1734 .
section 45 . Jump up ^ Whether Berkeley thought objects continued to exist when unperceived by finite minds , and if so , in what manner , is the subject of
serious debate among Berkeley scholars . Jump up ^ The Chautauquan , June 1883 , Volume 3 , Issue 9 , p. 543 Jump up ^ Scientific American , April 5 , 1884 , pg
218 .
</item 10>

<item 11>
If a tree falls in a forest
So then , how is it known that ' sound as it is mechanically understood ' will occur if that sound is not perceived ? Buddhist perspectives ( edit ) Tibetan (
edit ) from The Thirty - Seven Bodhisattva Practices by Ngulchu Thogme Zangpo , `` 22 Appearances are one 's own mind . From the beginning , mind 's nature is
free from the extremes of elaboration . Knowing this , not to engage the mind in subject - object duality is the bodhisattva 's practice . '' Zen ( edit ) Hui -
neng 's flag ( edit ) There is a well - known story of Hui - neng , a well - respected Buddhist monk who later became known as the founder of the Zen school ,
who one day happened to be passing by two monks . `` Two monks were arguing about the temple flag waving in the wind . One said , `` The flag moves . '' The
other said , `` The wind moves . '' They argued back and forth but could not agree . The Sixth Ancestor said , `` Gentlemen !
</item 11>

<item 12>
Stopping by Woods on a Snowy Evening
The poem is written in iambic tetrameter in the Rubaiyat stanza created by Edward Fitzgerald . Each verse ( save the last ) follows an a-a-b-a rhyming scheme ,
with the following verse 's a 's rhyming with that verse 's b , which is a chain rhyme ( another example is the terza rima used in Dante 's Inferno . ) Overall
, the rhyme scheme is AABA - BBCB - CCDC - DDDD . The text of the poem describes the thoughts of a lone rider ( the speaker ) , pausing at night in his travel
to watch snow falling in the woods . It ends with him reminding himself that , despite the loveliness of the view , `` I have promises to keep , / And miles to
go before I sleep . '' Use in eulogies ( edit ) In the early morning of November 23 , 1963 , Sid Davis of Westinghouse Broadcasting reported the arrival of
President John F. Kennedy 's casket to the White House .
</item 12>

<item 13>
If a tree falls in a forest
543 Jump up ^ Scientific American , April 5 , 1884 , pg 218 . Jump up ^ Mann , Charles Riborg and George Ransom Twiss . Physics . Scott , Foresman and Co. ,
1910 , p. 235 . ^ Jump up to : `` What is Philosophy ? -- Analysis '' , Plymouth State University , Philosophy Department Jump up ^ Bhaskar , R. ( 2008 ( 1975 )
) , A Realist Theory of Science , London : Verso , p. 21 . Jump up ^ Bhaskar , R. ( 2008 ( 1975 ) ) , A Realist Theory of Science , London : Verso , p. 13 .
Jump up ^ Marsh , D. ( 2002 ) , `` Marxism '' , in Marsh D. Stoker , G. ( Eds . ) , Theory and Methods in Political Science , Basingstoke : Palgrave Macmillan ,
p. 159 . Jump up ^ Marsh , D , & Furlong , P.
</item 13>

<item 14>
The question “If a tree falls in a forest and no one hears it, does it make a sound?” explores perception, reality, and knowledge of the unobserved. Similar
versions appeared in 19th-century magazines; its familiar wording dates to a 1910 physics textbook. Scientifically, a fall creates vibrations, but “sound” may
mean either those waves or the sensation of hearing. Philosophically, it connects to Berkeley’s idealism, realism, and the gap between reality and experience
</item 14>

<item 15>
If a tree falls in a forest
155 -- 158 . Jump up ^ Watts 1962 , pp. 111 -- 113 Jump up ^ A Buddhist Bible , `` Sutra Spoken by The Sixth Patriarch '' Retrieved from ``
https://en.wikipedia.org/w/index.php?title=If_a_tree_falls_in_a_forest&oldid=812540716 '' Categories : Fictional trees Riddles Philosophical problems Thought
experiments in philosophy of mind Talk Contents About Wikipedia Español فارسی עברית Македонски Nederlands Português Русский Svenska ไทย 中文 Edit links This page
was last edited on 28 November 2017 , at 12 : 14 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 15>

<item 16>
If a tree falls in a forest
`` The mind is like akasa ( space ) . Just as there are the objects in the akasa , so there are thoughts in the mind . The akasa is the counterpart of the mind
and objects are of thought . One can not hope to measure the universe and study the phenomena . It is impossible . For the objects are mental creations ... The
universe is only an object created by the mind and has its being in the mind . '' ( Talks with Sri Ramana Maharshi , pp. 478 -- 479 ) . `` The shrutis ( a
subdivision of the Vedas ) and the sages say that the objects are only mental creations . They have no substantive being . Investigate the matter and ascertain
the truth of the statement . The result will be the conclusion that the objective world is in the subjective consciousness . '' ( TWSRM , p. 479 ) . In popular
culture ( edit ) Canadian songwriter , social activist and environmentalist Bruce Cockburn poses the question in the chorus of his 1989 song `` If a Tree Falls
'' and frames it with his lyrics as a pressing question regarding the cause and effect of deforestation .
</item 16>

<item 17>
Stopping by Woods on a Snowy Evening
London : Oxford University Press . p. 181 . ISBN 0 - 19 - 502216 - 5 . In fact , the woods are not , as the Lathem edition would have it ( with its obtuse
emendation of a comma after the second adjective in line 13 ) , merely ' lovely , dark , and deep . ' Rather , as Frost in all the editions he supervised
intended , they are ' lovely , ( i.e. ) dark and deep ' ; the loveliness thereby partakes of the depth and darkness which make the woods so ominous . Jump up ^
`` My Brush with History - `` We Heard the Shots ... '' : Aboard the Press Bus in Dallas 40 Years Ago '' ( PDF ) . Archived from the original on 26 September
2012 . Retrieved 2013 - 06 - 30 . CS1 maint : BOT : original - url status unknown ( link ) Jump up ^ Davis , Sid ; Bennett , Susan ; Trost , Catherine ' Cathy '
; Rather , Daniel ' Dan ' Irvin Jr ( 2004 ) . `` Return To The White House '' .
</item 17>

<item 18>
If a tree falls in a forest
159 . Jump up ^ Marsh , D , & Furlong , P. ( 2002 ) , `` Ontology and Epistemology in Political Science '' , in Marsh D. Stoker , G. ( Eds . ) , Theory and
Methods in Political Science , Basingstoke : Palgrave Macmillan , p. 31 . Jump up ^ Callinicos , A. ( 2006 ) , The Resources of Critique , Cambridge : Polity ,
pp. 155 -- 158 . Jump up ^ Watts 1962 , pp.
</item 18>

<item 19>
If a tree falls in a forest
So the tree could have been heard , though nobody was around to do so . Knowledge of the unobserved world ( edit ) Main article : Observer - expectancy effect
Can we assume the unobserved world functions the same as the observed world ? -- e.g. , `` does observation affect outcome ? '' A similar question does not
involve whether or not an unobserved event occurs predictably , like it occurs when it is observed . The anthropic principle suggests that the observer , just
in its existence , may impose on the reality observed . However , most people , as well as scientists , assume that the observer does n't change whether the
tree - fall causes a sound or not , but this is an impossible claim to prove . However , many scientists would argue as follows , `` A truly unobserved event is
one which realises no effect ( imparts no information ) on any other ( where ' other ' might be e.g. , human , sound - recorder or rock ) , it therefore can
have no legacy in the present ( or ongoing ) wider physical universe .
</item 19>

<item 20>
Where the Red Fern Grows
As he tries to call them off , they look at him sadly and he cuts the tree down , which takes him two days and costs him blistered hands . In the end , when he
's about to give up his effort , Billy offers a short prayer for strength to continue . A strong wind starts to blow and the tree falls . Old Dan and Little Ann
take the raccoon down . Billy , Old Dan , and Little Ann go hunting almost every night and become well - known in the Ozarks . Billy and his grandfather make a
bet with Rubin and Rainie Pritchard that Old Dan and Little Ann can tree the `` ghost coon '' . It leads them on a long , complicated hunt , and Rubin and
Rainie want to give up . When they finally have it treed , Billy refuses to kill it . Rubin then orders his dog , Old Blue , to attack Old Dan , who is smaller
; and Rubin starts to beat Billy . Little Ann helps Old Dan , and together they injure Old Blue ; Rubin runs to attack them with an axe , but he trips , falls
on it and kills himself .
</item 20>
=== END ITEM id=7db47eef9db93da3 ===

=== ITEM id=32367a80e3d61d03 ===
Gold sentences and facts:
Sentence 0: Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.
  Fact 0.0: Aleksandr Ivanovsky lived from 1881 to 1968.
  Fact 0.1: Aleksandr Ivanovsky was a Russian screenwriter.
  Fact 0.2: Aleksandr Ivanovsky was a Russian film director.
  Fact 0.3: Aleksandr Ivanovsky worked during the Soviet era.
Sentence 1: Arthur Lubin (July 25, 1898 – May 12, 1995) was an American film director and producer who directed several "Abbott & Costello" films, "Phantom of the Opera" (1943), the "Francis the Talking Mule" series and created the talking-horse TV series "Mister Ed".
  Fact 1.0: Arthur Lubin was born on July 25, 1898.
  Fact 1.1: Arthur Lubin died on May 12, 1995.
  Fact 1.2: Arthur Lubin was an American film director.
  Fact 1.3: Arthur Lubin was an American producer.
  Fact 1.4: Arthur Lubin directed several 'Abbott & Costello' films.
  Fact 1.5: Arthur Lubin directed 'Phantom of the Opera', released in 1943.
  Fact 1.6: Arthur Lubin directed the 'Francis the Talking Mule' series.
  Fact 1.7: Arthur Lubin created the talking-horse TV series 'Mister Ed'.

Retrieved items:
<item 1>
Vladimir Ashkenazy
Vladimir Davidovich Ashkenazy (Russian: Влади́мир Дави́дович Ашкена́зи , "Vladimir Davidovich Ashkenazi"; born 6 July 1937) is an internationally recognized
solo pianist, chamber music performer, and conductor.

 He is originally from Russia and has held Icelandic citizenship since 1972.

 He has lived in Switzerland since 1978.

 Ashkenazy has collaborated with well-known orchestras and soloists.

 In addition, he has recorded a large storehouse of classical and romantic works.

 His recordings have earned him five Grammy awards plus Iceland's Order of the Falcon.
</item 1>

<item 2>
The entries span Soviet and Russian cinema from silent films to 1990s animation. Aleksandr Ivanovsky directed the silent biopic *The Palace and the Fortress*
(1924), romance *Comedienne* (1923), and historical drama *The Decembrists* (1927), plus operetta film *Silva* (1944) and comedy *Tamer of Tigers* (1955),
Lyudmila Kasatkina’s debut. Other works include the Oscar-n
</item 2>

<item 3>
Semyon Aranovich Gershgorin
Semyon Aronovich Gershgorin (August 24, 1901 – May 30, 1933) was a Soviet (born in Pruzhany, Belarus, Russian Empire) mathematician.

 He began as a student at the Petrograd Technological Institute in 1923, became a Professor in 1930, and was given an appointment at the Leningrad Mechanical
Engineering Institute in the same year.

 His contributions include the Gershgorin circle theorem.
</item 3>

<item 4>
Alexander Artemev
Alexander Vladimirovich "Sasha" Artemev (Russian: Александр Владимирович "Саша" Артемьев , Belarusian: Аляксандр Уладзіміравіч Арцем'еў ; born August 29, 1985)
is a retired American artistic gymnast.

 Artemev was a member of the bronze medal-winning U.S. team at the 2008 Olympic Games.

 He is the 2006 all-around U.S. national champion.

 Known for his ability on pommel horse, he is the 2007 and 2008 U.S. national champion on the pommel horse and won the bronze medal on the event at the 2006
World Championships.
</item 4>

<item 5>
Aleksei Petrenko
Aleksei Vasilyevich Petrenko (Russian: Алексей Васильевич Петренко ; 26 March 1938 – 22 February 2017) was a Soviet and Russian film and stage actor.

 He played Grigori Rasputin in the Elem Klimov's historical drama
</item 5>

<item 6>
Tchaikovsky’s Piano Concerto No. 2 (1879–80), dedicated to Nikolai Rubinstein, premiered in New York in 1881 with Madeline Schiller; Rubinstein died before
performing it. Tchaikovsky was an internationally celebrated Russian Romantic composer. Glinka’s 1848 “Kamarinskaya” pioneered orchestral writing based on
Russian folk music. Tchaikovsky’s student-era C-sharp-minor Sonata appeared posthumously. Swan
</item 6>

<item 7>
Vladimir Danilevich
Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич ; 4 September 1924 — 9 October 2001) was well-known Soviet and Russian Animator: who
successfully worked as the film director, the screenwriter, the art director and the animator.
</item 7>

<item 8>
Aleksandr Ivanovsky
Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.

 Ivanovsky was awarded the Stalin Prize in 1941, for his work on the 1940 film "Musical Story".

 His 1944 operetta film "Silva" was one of the most popular releases in the Soviet Union that year.
</item 8>

<item 9>
Anatoly Lunacharsky
Anatoly Vasilyevich Lunacharsky (Russian: Анато́лий Васи́льевич Лунача́рский , , 23 November [O.S. 11 November] 1875 – 26 December 1933) was a Russian Marxist
revolutionary and the first Soviet People's Commissar of Education responsible for culture and education.

 He was active as an art critic and journalist throughout his career.
</item 9>

<item 10>
Vladimir Arnold
Vladimir Igorevich Arnold (alternative spelling Arnol'd, Russian: Влади́мир И́горевич Арно́льд , 12 June 1937 – 3 June 2010) was a Soviet and Russian
mathematician.

 While he is best known for the Kolmogorov–Arnold–Moser theorem regarding the stability of integrable systems, he made important contributions in several areas
including dynamical systems theory, catastrophe theory, topology, algebraic geometry, symplectic geometry, differential equations, classical mechanics,
hydrodynamics and singularity theory, including posing the ADE classification problem, since his first main result—the solution of Hilbert's thirteenth problem
in 1957 at the age of 19.
</item 10>

<item 11>
Aleksandra Sokolovskaya
Aleksandra Lvovna Sokolovskaya (Russian: Александра Львовна Соколовская ; 1872 – c. 1938) was a Russian Marxist revolutionary and Leon Trotsky's first wife.

 She perished in the Great Purges no earlier than 1938.
</item 11>

<item 12>
The entries profile Russian and Soviet figures across science, arts, politics, and activism: entomologist and prolific author Pavel Marikovsky; film director
Aleksandr Ivanovsky; animator Vladimir Danilevich; actors and collectors Ekaterina and Vladimir Semenikhin; and actor Aleksei Petrenko. They also describe the
anti-tsarist Petrashevsky Circle and member Nikolay Speshnev, plus Marxist revolutionaries, thinkers, and officials including Bazarov, Bag
</item 12>

<item 13>
Anatoly Maltsev
Anatoly Ivanovich Maltsev (also: Malcev, Mal'cev; Russian: Анато́лий Ива́нович Ма́льцев; 27 November N.S./14 November O.S. 1909, Moscow Governorate – 7 June
1967, Novosibirsk) was born in Misheronsky, near Moscow, and died in Novosibirsk, USSR.

 He was a mathematician noted for his work on the decidability of various algebraic groups. Malcev algebras (generalisations of Lie algebras) are named after
him.
</item 13>

<item 14>
Otto Struve
Otto Struve (August 12, 1897 – April 6, 1963) was a astronomer.

 In Russian, his name is sometimes given as Otto Lyudvigovich Struve (Отто Людвигович Струве); however, he spent most of his life and his entire scientific
career in the United States.

 Otto was the descendant of famous astronomers of the Struve family; he was the son of Ludwig Struve, grandson of Otto Wilhelm von Struve and great-grandson of
Friedrich Georg Wilhelm von Struve.

 He was also the nephew of Karl Hermann Struve.
</item 14>

<item 15>
Arthur Lubin
Arthur Lubin (July 25, 1898 – May 12, 1995) was an American film director and producer who directed several "Abbott & Costello" films, "Phantom of the Opera"
(1943), the "Francis the Talking Mule" series and created the talking-horse TV series "Mister Ed".

 A prominent director for Universal Pictures in the 1940s and 1950s, he is perhaps best known today as the man who gave Clint Eastwood his first contract in
film.
</item 15>

<item 16>
Richard Lund
Richard Lund (9 July 1885 – 27 September 1960) was a Swedish film and theatre actor.

 He made his stage debut at Stora Teatern in Gothenburg in 1904 and later appeared in 73 films between 1912 and 1952, making his most important roles during the
silent film era.

 Among his best-known roles is that of Sir Archie in Mauritz Stiller's "Sir Arne's Treasure" (1919).

 He was the most prominent "first lover" of Swedish film during his heyday.
</item 16>

<item 17>
Pyotr Ilyich Tchaikovsky
Pyotr Ilyich Tchaikovsky ( ; Russian: Пётр Ильи́ч Чайко́вский ; 25 April/7 May 1840 – 25 October/6 November 1893), often anglicized as Peter Ilich Tchaikovsky,
was a Russian composer of the romantic period, some of whose works are among the most popular music in the classical repertoire.

 He was the first Russian composer whose music made a lasting impression internationally, bolstered by his appearances as a guest conductor in Europe and the
United States.

 Tchaikovsky was honored in 1884, by Emperor Alexander III, and awarded a lifetime pension.
</item 17>

<item 18>
Matvey Skobelev
Matvey Ivanovich Skobelev (Russian: Матве́й Ива́нович Ско́белев ; November 9, 1885, Baku – July 29, 1938, Moscow) was a Russian Marxist revolutionary and
politician.
</item 18>

<item 19>
Vladimir Bazarov
Vladimir Alexandrovich Bazarov ( Влади́мир Алекса́ндрович База́ров; 1874–1939) was a Russian Marxist revolutionary, journalist, philosopher, and economist, born
Vladimir Alexandrovich Rudnev.

 Bazarov is best remembered as a pioneer in the development of economic planning in the Soviet Union.
</item 19>

<item 20>
Vladimir Semenikhin
Vladimir Anatolievich Semenikhin (born August 31, 1967) is a Russian businessman, philanthropist, art collector and honorary consul.

 Semenikhin is the president of the Ekaterina Cultural Foundation, Chairman of the board of directors at Stroyteks Group of companies and the Honorary Consul of
Kazakhstan in the Principality of Monaco.
</item 20>
=== END ITEM id=32367a80e3d61d03 ===

=== ITEM id=d66df575a9fa5f7a ===
Gold sentences and facts:
Sentence 0:  Launched in 2006 and backed by Canadian industrialist David Harrison Gilmour (the founder of FIJI Water LLC), the bimonthly magazine is distributed by Zinio Systems, Inc.
  Fact 0.0: The magazine was launched in 2006.
  Fact 0.1: The magazine is backed by Canadian industrialist David Harrison Gilmour.
  Fact 0.2: David Harrison Gilmour is the founder of FIJI Water LLC.
  Fact 0.3: The magazine is bimonthly.
  Fact 0.4: The magazine is distributed by Zinio Systems, Inc.
Sentence 1:  The first issue appeared in January-February 2007.
  Fact 1.0: The first issue of the magazine appeared in January-February 2007.
Sentence 2: La Belle Assemblée (in full La Belle Assemblée or, Bell's Court and Fashionable Magazine Addressed Particularly to the Ladies) was a British women's magazine published from 1806 to 1837, founded by John Bell (1745–1831).
  Fact 2.0: La Belle Assemblée is also known in full as 'La Belle Assemblée or, Bell's Court and Fashionable Magazine Addressed Particularly to the Ladies'.
  Fact 2.1: La Belle Assemblée was a British women's magazine.
  Fact 2.2: La Belle Assemblée was published from 1806 to 1837.
  Fact 2.3: La Belle Assemblée was founded by John Bell.
  Fact 2.4: John Bell lived from 1745 to 1831.

Retrieved items:
<item 1>
Guillaume Morissette
Guillaume Morissette (born 1984) is a Canadian fiction writer and poet based in Montreal, Quebec.

 His work has frequently been associated with the Alt Lit movement, with Dazed & Confused magazine describing him as "Canada's Alt Lit poster boy."

 He has published stories, poems and essays online and in print, in venues such as "Maisonneuve", "Little Brother", "Broken Pencil", "Shabby Doll House" and
"Thought Catalog", and was listed as one of CBC Books' "Writers to Watch" for 2014.
</item 1>

<item 2>
Essence (magazine)
Essence is a monthly magazine for African American women between the ages of 18 and 49.

 It is the only magazine that focuses on reaching an audience of black women, revolves around the black woman experience, and has remained for a long period of
time.

 The magazine covers fashion, lifestyle and beauty, with an intimate girlfriend-to-girlfriend tone, and its slogan "Fierce, Fun, and Fabulous" suggests the
magazine's goal of empowering African-American women.

 The topics the magazine discusses range from celebrities, to fashion, to point-of-view pieces addressing current issues in the African-American community.

 A number of its readers engage closely and personally with the publication, and it claims to be the magazine "for and about Black women".
</item 2>

<item 3>
La Belle (ship)
La Belle was one of Robert de La Salle's four ships when he explored the Gulf of Mexico with the ill-fated mission of starting a French colony at the mouth of
the Mississippi River in 1685.

 "La Belle" was wrecked in present-day Matagorda Bay the following year, dooming La Salle's Texas colony to failure.

 For over three centuries the wreckage of "La Belle" lay forgotten until it was discovered by a team of state archaeologists in 1995.

 The discovery of La Salle's flagship was regarded as one of the most important archaeological finds of the century in Texas, and a major excavation was
launched by the state of Texas that, over a period of about a year, recovered the entire shipwreck and over a million artifacts.
</item 3>

<item 4>
Christian de la Mazière
Christian de la Mazière (August 22, 1922 in Tunis – February 15, 2006) was a journalist and member of the Charlemagne Division of the Waffen SS.

 He is known for discussing his role in the documentary "The Sorrow and the Pity" and also wrote a book titled "The Captive Dreamer".

 At the start of the war, he served in the French Army and was later retained in the military of Vichy France until 1942.

 After being discharged, he worked for the fascist newspaper "Le Pays Libre", joining the Charlemagne Division just before the Liberation of Paris in 1944.

 He was taken prisoner in Pomerania by Polish forces in the Red Army.
</item 4>

<item 5>
Villard (imprint)
Villard, also known as Villard Books, is a publishing imprint of Random House, one of the largest publishing companies in the world.

 It was founded in 1983.

 Villard began as an independent imprint of Random House and is currently a sub-imprint of Ballantine Books, itself an imprint of Random House.

 It was named after a Stanford White brownstone mansion on Madison Avenue that was the home of Random House for twenty years.
</item 5>

<item 6>
Auguste Brancart
August or Auguste Brancart (21 July 1851 - 1894?)

 was a Belgian publisher of pornographic literature, credited with the first publication of "My Secret Life".

 He published translations of English pornography into French and vice versa for English publishers such as Edward Avery.

 He also published work of the Decadent movement such as "Monsieur Vénus" by Rachilde.
</item 6>

<item 7>
Ernest Augustus, King of Hanover
Ernest Augustus (5 June 1771 – 18 November 1851) was King of Hanover from 20 June 1837 until his death.

 He was the fifth son and eighth child of King George III of the United Kingdom and Hanover.

 As a fifth son, Ernest seemed unlikely to become a monarch, but none of his four elder brothers had a legitimate son who survived infancy.

 The Salic Law, which barred succession to or through a female, prevailed in Hanover; therefore, when his elder brother King William IV died in 1837, Ernest
succeeded him as King of Hanover.

 In the United Kingdom the succession to the monarchy was determined by primogeniture and his niece Victoria succeeded to the throne, thus ending the personal
union between the British Isles and Hanover that had existed since 1714.
</item 7>

<item 8>
La Surprise de l'amour
Like many of Marivaux's , "La Surprise de l'amour" makes use of stock characters from the Commedia dell'arte.

 In this play, Arlequin and Columbine are featured.
</item 8>

<item 9>
André Laguerre
Marc André Laguerre (February 21, 1915 – January 18, 1979) was a journalist and magazine editor, best known as the managing editor of "Sports Illustrated" from
1960 to 1974, during which time he oversaw the growth in the magazine from a niche publication to become the industry leader in weekly sports magazines.

 It was under his leadership that the annual "Sports Illustrated Swimsuit Issue" was first published.

 When he retired in 1974, he had been managing editor of the magazine for 704 issues, then a record among magazines published by Time, Inc., SI's parent
company.
</item 9>

<item 10>
SexIs
SexIs Magazine is a quarterly print publication and daily webzine devoted to sex and sexual culture, founded in 2008 by Web Merchants, parent company of sex toy
e-tailer EdenFantasys.com.

 The first print issue debuted in November 2009, distributed nationwide as an insert in "BUST magazine".

 The website publishes articles, columns, video presentations and news items daily.
</item 10>

<item 11>
L'Arlésienne (Bizet)
Georges Bizet composed L'Arlésienne as incidental music to Alphonse Daudet's play of the same name, usually translated as "The Girl from Arles".

 It was first performed on 1 October 1872 at the Vaudeville Theatre (now a cinema known as the Gaumont Opéra).

 Bizet's music consists of 27 numbers (some only a few bars) for voice, chorus, and small orchestra, ranging from short solos to longer entr'actes. Bizet
himself played the harmonium backstage at the premiere performance.
</item 11>

<item 12>
Elle (magazine)
Elle is a worldwide lifestyle magazine of French origin that focuses on fashion, beauty, health, and entertainment.

 "Elle" is also the world's best-selling fashion magazine.

 It was founded by Pierre Lazareff and his wife Hélène Gordon in 1945.

 The title, in French, means "she" or "her".
</item 12>

<item 13>
Annales de chimie et de physique
Annales de chimie et de physique (French for "Annals of Chemistry and of Physics") is a scientific journal that was founded in Paris, France, in 1789 under the
title "Annales de chimie".

 One of the early editors was the French chemist Antoine Lavoisier.

 In 1815, it became the "Annales de chimie et de physique", and was published under that name for the next 100 years.
</item 13>

<item 14>
La Belle Assemblée
La Belle Assemblée (in full La Belle Assemblée or, Bell's Court and Fashionable Magazine Addressed Particularly to the Ladies) was a British women's magazine
published from 1806 to 1837, founded by John Bell (1745–1831).
</item 14>

<item 15>
VIVmag
VIVmag is one of the earliest exclusively digital, interactive women's lifestyle magazines.

 Launched in 2006 and backed by Canadian industrialist David Harrison Gilmour (the founder of FIJI Water LLC), the bimonthly magazine is distributed by Zinio
Systems, Inc.

 The first issue appeared in January-February 2007.

 There is no print version.

 The paperless title can be viewed in most browsers or downloaded to your computer and read via the Zinio Reader.

 The magazine is based in Thousand Oaks, California.
</item 15>

<item 16>
Diva (magazine)
DIVA is a leading lesbian magazine in the United Kingdom, published monthly.

 It was launched in March 1994 by Millivres Ltd, under the editorship of Frances Williams and is now published by Twin Media Group, which is owned by Silke
Bader and Linda Riley.

 Silke Bader is also the publisher of Curve magazine in the USA and LOTL in Australia, and Linda Riley runs the European Diversity Awards and is the former
publisher of g3 magazine in the UK.
</item 16>

<item 17>
Cult MTL
Cult MTL is an English language arts, culture and news website and monthly print publication, based in Montreal, Quebec, Canada.

 Its first print edition appeared on 7 September 2012.

 It was created only a few months after Montreal's last English-language alternative weekly, "Montreal Mirror", was unceremoniously closed by its parent
company, Quebecor.

 The founding editor's of "Cult MTL" were also involved with the "Mirror".

 In August 2013 the print version of the magazine was started.
</item 17>

<item 18>
La Belle Province (restaurant)
La Belle Province (English: The Beautiful Province ) is a well-known fast food restaurant chain in the province of Quebec, Canada.

 It is also known as "LBP", "LB", "BP", "La Belle Pro", "Belle Pro", "La Belle" or "Labelle", as nicknames.

 Each location is independently franchised; some are open 24 hours a day.
</item 18>

<item 19>
Guylaine Maroist
Guylaine Maroist is a Canadian journalist, filmmaker, musician, scriptwriter and film director.

 She is well known for her documentary productions such as "Gentilly or Not To Be", "Time Bombs", "The Disunited States of Canada", and "God Save Justin
Trudeau".

 In 2011 she received the Governor General’s History Award for Popular History (The Pierre Berton Award) for her TV documentary series "J’ai la mémoire qui
tourne" ("My Memories On a Roll").

 She is President of Productions de la Ruelle, a documentary film production company in Montreal, and President of Les Artistes pour la Paix, a Quebec NGO
advocating peace and nuclear disarmament.
</item 19>

<item 20>
Louis Coues Page
Louis Coues Page (1869–1956) was a publisher in Boston, Massachusetts.

 Born in Zurich to American parents, he attended Harvard College and worked for Boston publishers Estes & Lauriat, 1891–1892.

 In 1896 he bought the Joseph Knight Company and renamed it L.C. Page & Company; around 1914 it became The Page Company.

 It issued works of "art, travel, music, belles lettres" and fiction for adults and children.

 It operated from offices on Beacon Street in Beacon Hill.

 Authors published by the firm included Bliss Carman, Julia Caroline Dorr, Lucy Maud Montgomery, and Eleanor H. Porter.

 In 1914 the Page Company acquired Dana Estes & Co.
</item 20>
=== END ITEM id=d66df575a9fa5f7a ===

=== ITEM id=a7008830149daac2 ===
Gold sentences and facts:
Sentence 0: Symphony No. 40 in G minor , KV. 550 was written by Wolfgang Amadeus Mozart in 1788 . It is sometimes referred to as the `` Great G minor symphony '' , to distinguish it from the `` Little G minor symphony '' , No. 25 . The two are the only extant minor key symphonies Mozart wrote .
  Fact 0.0: Symphony No. 40 in G minor, KV. 550 was written by Wolfgang Amadeus Mozart.
  Fact 0.1: Symphony No. 40 in G minor, KV. 550 was written in 1788.
  Fact 0.2: Symphony No. 40 in G minor, KV. 550 is sometimes referred to as the 'Great G minor symphony'.
  Fact 0.3: The Great G minor symphony is distinguished from the 'Little G minor symphony', No. 25.
  Fact 0.4: Symphony No. 40 and the Little G minor symphony, No. 25, are the only extant minor key symphonies Mozart wrote.

Retrieved items:
<item 1>
Symphony No. 40 (Mozart)
Zaslaw adds : `` The version without clarinets must also have been performed , for the reorchestrated version of two passages in the slow movement , which
exists in Mozart 's hand , must have resulted from his having heard the work and discovered an aspect needing improvement '' . Regarding the concerts for which
the Symphony was originally intended when it was composed in 1788 , Otto Erich Deutsch suggests that Mozart was preparing to hold a series of three `` Concerts
in the Casino '' , in a new casino in the Spiegelgasse owned by Philipp Otto . Mozart even sent a pair of tickets for this series to his friend Michael Puchberg
. But it seems impossible to determine whether the concert series was held , or was cancelled for lack of interest . Zaslaw suggests that only the first of the
three concerts was actually held . The Music ( edit ) The symphony is scored ( in its revised version ) for flute , 2 oboes , 2 clarinets , 2 bassoons , 2 horns
, and strings .
</item 1>

<item 2>
Symphony No. 40 (Mozart)
page was last edited on 13 February 2018 , at 16 : 41 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may
apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a
non-profit organization . About Wikipedia
</item 2>

<item 3>
Symphony No. 40 (Mozart)
Passage quoted may be viewed on line at Google Books : ( 5 ) . Schoenberg , Arnold ( 1954 , rvs. 1969 ) . Structural Functions of Harmony . New York : W.W.
Norton & Company . Analyzes the wide - ranging development sections of both outer movements at some length . Swafford , Jan ( 1997 ) . Johannes Brahms : A
Biography . New York : Alfred A. Knopf . Zaslaw , Neal ( 1983 ) . Introductory notes to a recording of the 31st and 40th Symphonies made by Christopher Hogwood
and the Academy of Ancient Music , Oiseau - Lyre 410 - 197 - 2 . Zaslaw , Neal ( 1994 ) . `` Mozart as Working Stiff '' . In James M. Morris , ed . On Mozart ,
. Washington : Woodrow Wilson Center Press . Zaslaw , Neal , and William Cowdery ( 1990 ) .
</item 3>

<item 4>
Symphony No. 40 (Mozart)
Jump up ^ Milada Jonášová : `` Eine Aufführung der g - moll - Sinfonie KV 550 bei Baron van Swieten im Beisein Mozarts '' , in : Mozart Studien 20 , Tutzing
2011 , pp. 253 -- 268 . An abridged English translation was published in the Newsletter of the Mozart Society of America 16.1 ( 2012 ) , currently available on
line at ( 2 ) . The letter reads `` im Wien habe ich selbst es von verstorbenem Mozart gehört , als Er sie bei Baron Wanswiten ( sic ) hat produciren lassen ,
das ( s ) er wärend der production aus dem Zimmer sich hat entfernen müssen , wie man Sie unrichtig aufgeführt hat '' , meaning `` and in Vienna I have heard
myself from the departed Mozart , that when he had it performed in Baron Wanswiten 's rooms , he had to leave the room during the performance because it was
being played so incorrectly '' . Jump up ^ List from Zaslaw 1983 .
</item 4>

<item 5>
Symphony No. 40 (Mozart)
The contrapuntal opening bars of this movement appear thus in keyboard reduction : The minuet begins with an angry , cross-accented hemiola rhythm and a pair of
three - bar phrases , as shown in the following piano reduction : Various commentators have asserted that while the music is labelled `` minuet '' , it would
hardly be suitable for dancing . The contrasting gentle trio section , in G major , alternates the playing of the string section with that of the winds . The
fourth movement opens with a series of rapidly ascending notes outlining the tonic triad illustrating what is commonly referred to as the Mannheim rocket . The
movement is written largely in eight - bar phrases , following the general tendency toward rhythmic squareness in the finales of classical - era symphonies . A
remarkable modulating passage in which every tone in the chromatic scale but one is played , strongly destabilising the key , occurs at the beginning of the
development section . The single note left out is in fact a G ( the tonic ) . The symphony typically has a duration of about 25 minutes . Reception ( edit )
This work has elicited varying interpretations from critics .
</item 5>

<item 6>
Symphony No. 40 (Mozart)
Nikolaus Harnoncourt conjectured that Mozart composed the three symphonies as a unified work , pointing , among other things , to the fact that the Symphony No.
40 , as the middle work , has no introduction ( unlike No. 39 ) and does not have a finale of the scale of No. 41 's . The 40th symphony exists in two versions
, differing primarily in that one includes parts for a pair of clarinets ( with suitable adjustments made in the other wind parts ) . Most likely , the clarinet
parts were added in a revised version . The autograph scores of both versions were acquired in the 1860s by Johannes Brahms , who later donated the manuscripts
to the Gesellschaft der Musikfreunde in Vienna , where they reside today . Premiere ( edit ) As Neal Zaslaw has pointed out , writers on Mozart have often
suggested -- or even asserted -- that Mozart never heard his 40th Symphony performed . Some commentators go further , suggesting that Mozart wrote the symphony
( and its companions , Nos.
</item 6>

<item 7>
Symphony No. 40 (Mozart)
17 ( K. 129 ) No. 18 ( K. 130 ) No. 19 ( K. 132 ) No. 20 ( K. 133 ) No. 21 ( K. 134 ) No. 22 ( K. 162 ) No. 23 ( K. 181 ) No. 24 ( K. 182 ) No. 25 ( K. 183 )
No. 26 ( K. 184 ) No. 27 ( K. 199 ) No. 28 ( K. 200 ) No. 29 ( K. 201 ) No. 30 ( K. 202 ) No. 31 ( K. 297 , Paris ) No. 32 ( K. 318 ) No. 33 ( K. 319 ) No. 34 (
K. 338 ) No. 35 ( K. 385 , Haffner ) No. 36 ( K. 425 , Linz ) No. 37 ( K. 444 ) No. 38 ( K. 504 , Prague ) No. 39 ( K. 543 ) No.
</item 7>

<item 8>
Symphony No. 40 (Mozart)
See media help . Notes ( edit ) Jump up ^ A possible exception is the so - called `` Odense Symphony '' , whose attribution to Mozart is doubtful ; see Mozart
symphonies of spurious or doubtful authenticity . Jump up ^ Heartz 2009 , p. 207 . ^ Jump up to : Deutsch 1965 , p. 320 . Jump up ^ Clements , Andrew ( 23 July
2014 ) . `` Mozart : The Last Symphonies review -- a thrilling journey through a tantalising new theory '' . The Guardian . Jump up ^ Zaslaw 1983 , p. 10 . Jump
up ^ See Zaslaw ( 1983 , p. 10 ) , Swafford ( 1997 , p. 287 ) , and ( 1 ) . Jump up ^ For discussion of claims of this sort , see Zaslaw 1994 ; the quotation
from Einstein is taken from this source .
</item 8>

<item 9>
Symphony No. 40 (Mozart)
74g K. 81 K. 95 K. 97 K. 75 K. 98 K. 111 + 120 K. 96 K. 161 K. 135 + 61h K. 196 + 121 K. 208 + 102 Numbered No. 1 ( K. 16 ) No. 2 ( K. 17 ) No. 3 ( K. 18 ) No.
4 ( K. 19 ) No. 5 ( K. 22 ) No. 6 ( K. 43 ) No. 7 ( K. 45 ) No. 8 ( K. 48 ) No. 9 ( K. 73 ) No. 10 ( K. 74 ) No. 11 ( K. 84 ) No. 12 ( K. 110 ) No. 13 ( K. 112
) No. 14 ( K. 114 ) No. 15 ( K. 124 ) No. 16 ( K. 128 ) No. 17 ( K. 129 ) No. 18 ( K. 130 ) No.
</item 9>

<item 10>
Symphony No. 40 (Mozart)
The work is in four movements , in the usual arrangement for a classical - style symphony ( fast movement , slow movement , minuet , fast movement ) : Molto
allegro , Andante , Menuetto . Allegretto -- Trio , Finale . Allegro assai , The first movement begins darkly , not with its first theme but with accompaniment
, played by the lower strings with divided violas . The technique of beginning a work with an accompaniment figure was later used by Mozart in his last piano
concerto ( KV. 595 ) and later became a favourite of the Romantics ( examples include the openings of Mendelssohn 's Violin Concerto and Sergei Rachmaninoff 's
Third Piano Concerto ) . The first theme is as follows . The second movement is a lyrical work in time . It is in the subdominant key of the relative major of G
minor ( B ♭ major ) : E ♭ major .
</item 10>

<item 11>
Symphony No. 40 (Mozart)
Symphony No. 40 ( Mozart ) - wikipedia Symphony No. 40 ( Mozart ) Jump to : navigation , search Symphony No. 40 in G minor , KV. 550 was written by Wolfgang
Amadeus Mozart in 1788 . It is sometimes referred to as the `` Great G minor symphony '' , to distinguish it from the `` Little G minor symphony '' , No. 25 .
The two are the only extant minor key symphonies Mozart wrote . Contents ( hide ) 1 Composition 2 Premiere 3 The music 4 Reception 5 Influence 6 First recording
7 Media 8 Notes 9 References 10 External links Composition ( edit ) The date of completion of this symphony is known exactly , since Mozart in his mature years
kept a full catalog of his completed works ; he entered the 40th Symphony into it on 25 July 1788 . Work on the symphony occupied an exceptionally productive
period of just a few weeks during which time he also completed the 39th and 41st symphonies ( 26 June and 10 August , respectively ) .
</item 11>

<item 12>
Symphony No. 40 (Mozart)
Zaslaw , Neal , and William Cowdery ( 1990 ) . The Compleat Mozart : A Guide to the Musical Works of Wolfgang Amadeus Mozart . New York : W.W. Norton & Company
. Extracts cited are viewable online at Google Books : ( 6 ) . External links ( edit ) Wikimedia Commons has media related to Symphony No. 40 ( Mozart ) .
Versions of the score : Sinfonie in g minor K. 550 ( 1st version ) : Score and critical report ( in German ) in the Neue Mozart - Ausgabe Sinfonie in g minor K.
550 ( 2nd version ) : Score in the Neue Mozart - Ausgabe Symphony No. 40 : Scores at the International Music Score Library Project ( IMSLP ) Kalmus miniature
editions , from the William and Gayle Cook Music Library at the Indiana University Jacobs School of Music A Public Domain version by the Columbia University
Orchestra at TEOC Classical Music Radio : Symphony No.
</item 12>

<item 13>
Symphony No. 40 (Mozart)
334 . Jump up ^ Hopkins 1981 . Jump up ^ Nottebohm 1887 , p. 531 . Jump up ^ Zaslaw and Cowdery 1990 , p. 210 . Jump up ^ See No. 38 , the aria `` Erblicke hier
, bethörter Mensch '' . Source : Zaslaw and Cowdery 1990 , p. 210 ) . Jump up ^ `` Wolfgang Amadeus Mozart - Symphony in G Minor '' . Discography of American
Historical Recordings . References ( edit ) Biba , Otto ( 2009 ) . `` Kommentar '' , Wolfgang Amadeus Mozart . Sinfonie g - moll , KV 550 . Autographe Partitur
. Erste und zweite Fassung . Faksimile - Ausgabe . Gesellschaft der Musikfreunde in Wien , p. 8 . Deutsch , Otto Erich ( 1965 ) . Mozart : A Documentary
Biography . Stanford , CA : Stanford University Press .
</item 13>

<item 14>
Symphony No. 40 (Mozart)
These include : Dresden , 14 April 1789 , during Mozart 's Berlin journey Leipzig , 12 May 1789 , on the same trip Frankfurt , 15 October 1790 Copies survive of
a poster for a concert given by the Tonkünstlersocietät ( Society of Musicians ) 17 April 1791 in the Burgtheater in Vienna , conducted by Mozart 's colleague
Antonio Salieri . The first item on the program was billed as `` A Grand Symphony composed by Herr Mozart '' . Most important is the fact that Mozart revised
his symphony ( see above ) . As Zaslaw says , this `` demonstrates that ( the symphony ) was performed , for Mozart would hardly have gone to the trouble of
adding the clarinets and rewriting the flutes and oboes to accommodate them , had he not had a specific performance in view '' . The orchestra for the 1791
Vienna concert included the clarinetist brothers Anton and Johann Nepomuk Stadler ; which , as Zaslaw points out , limits the possibilities to just the 39th and
40th symphonies .
</item 14>

<item 15>
Symphony No. 40 (Mozart)
Reception ( edit ) This work has elicited varying interpretations from critics . Robert Schumann regarded it as possessing `` Grecian lightness and grace '' .
Donald Francis Tovey saw in it the character of opera buffa . Almost certainly , however , the most common perception today is that the symphony is tragic in
tone and intensely emotional ; for example , Charles Rosen ( in The Classical Style ) has called the symphony `` a work of passion , violence , and grief '' .
Although interpretations differ , the symphony is unquestionably one of Mozart 's most greatly admired works , and it is frequently performed and recorded .
Influence ( edit ) Ludwig van Beethoven knew the symphony well , copying out 29 bars from the score in one of his sketchbooks . As Gustav Nottebohm observed in
1887 , the copied bars appear amid the sketches for Beethoven 's Fifth Symphony , whose third movement begins with a pitch sequence similar to that of Mozart 's
finale ( see example above ) .
</item 15>

<item 16>
Symphony No. 40 (Mozart)
Franz Schubert likewise copied down the music of Mozart 's minuet , and the minuet of his Fifth Symphony strongly evokes Mozart 's . Zaslaw has suggested that a
passage late in Joseph Haydn 's oratorio The Seasons ( 1801 ) , a meditation on death , quotes the second movement of the 40th Symphony and was included by
Haydn as a memorial to his long - dead friend . First recording ( edit ) The first known recording of the 40th Symphony is by the Victor Recording Company and
issued in 1915 under the title `` Symphony in G Minor '' . The Victor Concert Orchestra performed under the direction of conductor Walter B. Rogers . Media (
edit ) The following files contain a digital recording of a performance of the 40th Symphony by the Fulda Symphonic Orchestra . The performance took place on
March 18 , 2001 in the Orangerie in Fulda , Germany . 1st movement Molto allegro 2nd movement Andante 3rd movement Menuetto , Allegretto - Trio 4th movement
Allegro assai Problems playing these files ? See media help .
</item 16>

<item 17>
Symphony No. 40 (Mozart)
504 , Prague ) No. 39 ( K. 543 ) No. 40 ( K. 550 ) No. 41 ( K. 551 , Jupiter ) Lost K. 19b K. 66c K. 66d K. 66e K. Anh. C 11.07 K. Anh. C 11.08 No. 2 now
attributed to Leopold Mozart . No. 3 now attributed to Carl Friedrich Abel . No. 37 now attributed to Michael Haydn . List of symphonies by Wolfgang Amadeus
Mozart List of spurious / doubtful Mozart symphonies LCCN : n81018421 GND : 300111150 BNF : cb13915276b ( data ) Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Symphony_No._40_(Mozart)&oldid=825476175 '' Categories : Symphonies by Wolfgang Amadeus Mozart 1788 compositions
Compositions in G minor Hidden categories : All articles with specifically marked weasel - worded phrases Articles with specifically marked weasel - worded
phrases from
</item 17>

<item 18>
Symphony No. 40 (Mozart)
40 The apartment where Mozart wrote his last three Symphonies : Michael Lorenz , `` Mozart 's Apartment on the Alsergrund '' Article online Wolfgang Amadeus
Mozart Biography Biographies Birthplace Grand tour Name Nationality Scatology Smallpox Italy Berlin Prague Death Music Köchel catalogue List of compositions
Concert arias , songs , canons Dances Horn concertos Masses Operas Piano concertos Works for solo piano Sonatas Symphonies Compositional method Family Leopold
Mozart Anna Maria Mozart Maria Anna Mozart ( Nannerl ) Constanze Mozart Maria Anna Thekla Mozart ( Bäsle ) Franz Xaver Wolfgang Mozart Karl Thomas Mozart Johann
Georg Mozart Joseph Lange Cäcilia Weber Josepha Weber Aloysia Weber Sophie Weber Georg Nissen Family trees Influences Beethoven Catholic Church Freemasonry
Haydn Salieri Related Mozart in popular culture Book ( hide ) Symphonies by Wolfgang Amadeus Mozart Unnumbered K. 16a ( Odense ) K. 19a K. 45a ( Old Lambach )
K. 76 K. 45b K. 74g K. 81 K. 95 K. 97 K.
</item 18>

<item 19>
Symphony No. 40 (Mozart)
Some commentators go further , suggesting that Mozart wrote the symphony ( and its companions , Nos. 39 and 41 ) without even intending it to be performed , but
rather for posterity ; as ( to use Alfred Einstein 's words ) , an `` appeal to eternity '' . Modern scholarship suggests that these conjectures are not correct
. First , in a recently discovered 10 July 1802 letter by the musician Johann Wenzel ( 1762 -- 1831 ) to the publisher Ambrosius Kühnel in Leipzig , Wenzel
refers to a performance of the symphony at the home of Baron Gottfried van Swieten with Mozart present , but the execution was so poor that the composer had to
leave the room . There is strong circumstantial evidence for other , probably better , performances . On several occasions between the composition of the
symphony and the composer 's death , symphony concerts were given featuring Mozart 's music for which copies of the program have survived , announcing a
symphony unidentified by date or key .
</item 19>

<item 20>
Mozart completed Symphony No. 40 in G minor, K. 550, on July 25, 1788, during the few weeks in which he also wrote Symphonies 39 and 41. One of his only two
surviving minor-key symphonies, it exists in versions with and without clarinets; the revision suggests Mozart expected performances, despite uncertainty about
its premiere. Its four movements last about 25 minutes and feature a restless opening, lyrical Andante,
</item 20>
=== END ITEM id=a7008830149daac2 ===
