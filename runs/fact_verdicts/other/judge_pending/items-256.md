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

=== ITEM id=abe4f1e450f47c6b ===
Gold sentences and facts:
Sentence 0: As a technique for drawing , the closest predecesor to the pencil was Silverpoint until in 1565 ( some sources say as early as 1500 ) , a large deposit of graphite was discovered on the approach to Grey Knotts from the hamlet of Seathwaite in Borrowdale parish , Cumbria , England . This particular deposit of graphite was extremely pure and solid , and it could easily be sawn into sticks . It remains the only large - scale deposit of graphite ever found in this solid form . Chemistry was in its infancy and the substance was thought to be a form of lead . Consequently , it was called plumbago ( Latin for `` lead ore '' ) . Because the pencil core is still referred to as `` lead '' , or a `` lead '' , many people have the misconception that the graphite in the pencil is lead , and the black core of pencils is still referred to as lead , even though it never contained the element lead . The words for pencil in German ( bleistift ) , Irish ( peann luaidhe ) , Arabic ( قلم رصاص qalam raṣāṣ ) , and some other languages literally mean lead pen .
  Fact 0.0: Before the pencil, the closest predecessor as a drawing technique was Silverpoint, until 1565 (some sources say as early as 1500).
  Fact 0.1: A large deposit of graphite was discovered on the approach to Grey Knotts from the hamlet of Seathwaite.
  Fact 0.2: The Grey Knotts graphite deposit is in Borrowdale parish, Cumbria, England.
  Fact 0.3: The graphite deposit at Grey Knotts was extremely pure and solid.
  Fact 0.4: The graphite deposit at Grey Knotts could easily be sawn into sticks.
  Fact 0.5: The Grey Knotts graphite deposit remains the only large-scale deposit of graphite ever found in this solid form.
  Fact 0.6: Chemistry was in its infancy when the graphite was found.
  Fact 0.7: The substance was thought to be a form of lead.
  Fact 0.8: The substance was called plumbago, Latin for 'lead ore'.
  Fact 0.9: The pencil core is still referred to as 'lead' or 'a lead'.
  Fact 0.10: Many people have the misconception that the graphite in the pencil is lead.
  Fact 0.11: The black core of pencils is still referred to as lead.
  Fact 0.12: The black core of pencils never contained the element lead.
  Fact 0.13: The German word for pencil, bleistift, literally means lead pen.
  Fact 0.14: The Irish word for pencil, peann luaidhe, literally means lead pen.
  Fact 0.15: The Arabic word for pencil, قلم رصاص (qalam raṣāṣ), literally means lead pen.
  Fact 0.16: Some other languages also use words for pencil that literally mean lead pen.

Retrieved items:
<item 1>
Over 14 billion pencils are made annually. Besides cedar, manufacturers use basswood, alder and Southeast Asian woods; Jelutong is controversial, while
environmentalists favor Pulai. Hymen Lipman patented the attached eraser in 1858, sold the patent to Joseph Reckendorfer in 1862, and lost the resulting
infringement case when the US Supreme Court invalidated it in 1875. Pencil extenders helped people use stubs before mass production made replacement cheap
</item 1>

<item 2>
Pencil
Consequently , it was called plumbago ( Latin for `` lead ore '' ) . Because the pencil core is still referred to as `` lead '' , or a `` lead '' , many people
have the misconception that the graphite in the pencil is lead , and the black core of pencils is still referred to as lead , even though it never contained the
element lead . The words for pencil in German ( bleistift ) , Irish ( peann luaidhe ) , Arabic ( قلم رصاص qalam raṣāṣ ) , and some other languages literally
mean lead pen . The value of graphite would soon be realised to be enormous , mainly because it could be used to line the moulds for cannonballs ; the mines
were taken over by the Crown and were guarded . When sufficient stores of graphite had been accumulated , the mines were flooded to prevent theft until more was
required . The usefulness of graphite for pencils was discovered as well , but graphite for pencils had to be smuggled . The news of the usefulness of these
early pencils spread far and wide , attracting the attention of artists all over the known world . Because graphite is soft , it requires some form of
encasement .
</item 2>

<item 3>
Pencil
Over 14 billion pencils are manufactured worldwide annually . Less popular alternatives to cedar include basswood and alder . In Southeast Asia the wood
Jelutong may be used to create pencils ( though the use of this rainforest species is controversial ) . Environmentalists prefer the use of Pulai -- another
wood native to the region and used in pencil manufacturing . Eraser attached Attached eraser on the left ; Pencil lead on the right On 30 March 1858 , Hymen
Lipman received the first patent for attaching an eraser to the end of a pencil . In 1862 , Lipman sold his patent to Joseph Reckendorfer for $100,000 , who
went on to sue pencil manufacturer Faber - Castell for infringement . In 1875 , the Supreme Court of the US ruled against Reckendorfer declaring the patent
invalid . Pencil extenders Main article : Pencil extender Historian Henry Petroski notes that while ever more efficient means of mass production of pencils has
driven the replacement cost of a pencil down , before this people would continue to use even the stub of a pencil .
</item 3>

<item 4>
Pencil
Archived from the original on 28 July 2014 . Retrieved 23 July 2009 . Jump up ^ World 's largest pencil Archived 29 December 2008 at the Wayback Machine ... The
Pencil Pages . Jump up ^ World 's largest pencil unveiled in New York Archived 17 May 2017 at the Wayback Machine ... Sri Chinmoy News . Jump up ^ World 's
largest pencil Archived 5 January 2009 at the Wayback Machine . ( video ) . Metacafe.com . Jump up ^ Harold Grossman . US Patent 3,360,489 , issued 26 December
1967 Jump up ^ For information about this invention see the writeup on ADL Chronicles The Epcon Plastic Pencil Archived 8 July 2011 at the Wayback Machine. ,
adlittlechronicles.blogspot.com . Jump up ^ `` Graphite -- Identification , toxicity , use , water pollution potential , ecological toxicity , and regulatory
information '' . Pesticideinfo.org . Archived from the original on 18 June 2009 . Retrieved 23 July 2009 .
</item 4>

<item 5>
Pencil
This method of manufacture , which had been earlier discovered by the Austrian Joseph Hardtmuth , the founder of the Koh - I - Noor in 1790 , remains in use .
In 1802 , the production of graphite leads from graphite and clay was patented by the Koh - I - Noor company in Vienna . In England , pencils continued to be
made from whole sawn graphite . Henry Bessemer 's first successful invention ( 1838 ) was a method of compressing graphite powder into solid graphite thus
allowing the waste from sawing to be reused . The pencil in america Pencil , perhaps made by Henry David Thoreau , in the Concord Museum Pencil manufacturing .
The top sequence shows the old method that required pieces of graphite to be cut to size ; the lower sequence is the new , current method using rods of graphite
and clay . American colonists imported pencils from Europe until after the American Revolution . Benjamin Franklin advertised pencils for sale in his
Pennsylvania Gazette in 1729 , and George Washington used a three - inch pencil when he surveyed the Ohio Territory in 1762 .
</item 5>

<item 6>
“Pencil” originally meant a fine camel-hair brush; earlier writing tools included Roman metal styluses. Modern graphite pencils developed after a rich,
unusually pure deposit was discovered in Borrowdale, England, in the 16th century. Called “plumbago,” graphite was mistakenly associated with lead, though
pencil cores contain none. Early graphite sticks were wrapped in string or sheepskin; wood casings followed, and later methods mixed graphite powder with clay.
Pencil residue is harmless, though historic
</item 6>

<item 7>
Pencil
Because graphite is soft , it requires some form of encasement . Graphite sticks were initially wrapped in string or sheepskin for stability . England would
enjoy a monopoly on the production of pencils until a method of reconstituting the graphite powder was found in 1662 in Italy . However , the distinctively
square English pencils continued to be made with sticks cut from natural graphite into the 1860s . The town of Keswick , near the original findings of block
graphite , still manufactures pencils , the factory also being the location of the Cumberland Pencil Museum . The meaning of `` graphite writing implement ''
apparently evolved late in the 16th century . Wood holders added Palomino Blackwing 602 pencils Around 1560 , an Italian couple named Simonio and Lyndiana
Bernacotti made what are likely the first blueprints for the modern , wood - encased carpentry pencil . Their version was a flat , oval , more compact type of
pencil . Their concept involved the hollowing out of a stick of juniper wood .
</item 7>

<item 8>
Pencils evolved from graphite inserted into hollowed juniper to glued wooden halves enclosing a graphite core. In 1795, Nicolas-Jacques Conté developed
kiln-fired graphite-and-clay rods, whose hardness varies with the clay ratio; this method remains standard. American production grew from William Munroe’s 1812
pencils, with Ebenezer Wood mechanizing manufacture and Joseph Dixon pioneering mass production. Modern cores mix, shape, fire, and wax graphite and clay;
grooved cedar
</item 8>

<item 9>
Pencil
They are often called `` woodless '' pencils . They are used primarily for art purposes as the lack of casing allows for covering larger spaces more easily ,
creating different effects , and providing greater economy as the entirety of the pencil is used . They are available in the same darkness range as wood -
encased graphite pencils . Liquid graphite pencils These are pencils that write like pens . The technology was first invented in 1955 by Scripto and Parker Pens
. Scripto 's liquid graphite formula came out about three months before Parker 's liquid lead formula . To avoid a lengthy patent fight the two companies agreed
to share their formulas . Charcoal pencils Are made of charcoal and provide fuller blacks than graphite pencils , but tend to smudge easily and are more
abrasive than graphite . Sepia - toned and white pencils are also available for duotone techniques . Carbon pencils They generally are made of a mixture of clay
and lamp black , but are sometimes blended with charcoal or graphite depending on the darkness and manufacturer . They produce a fuller black than graphite
pencils , but are smoother than charcoal . Coloured pencils , or pencil crayons These have wax - like cores with pigment and other fillers .
</item 9>

<item 10>
Pencils mark by abrasion, usually using graphite–clay cores in wood or mechanical casings; they are erasable and contain no lead. Grades range from hard, light
H to soft, dark B, with HB standard, though grading varies by maker. Specialized types include colored, grease, watercolor, copying, carpenter’s, and woodless
pencils. Modern cores derive from Conté’s 1795 graphite-and-clay method, following Borrowdale’s 16th
</item 10>

<item 11>
Pencil
p. 419 . Archived from the original on 17 January 2018 . Jump up ^ Steven S. Zumdahl & Susan A. Zumdahl ( 2008 ) . `` No lead pencils '' . Chemistry . Belmont ,
CA : Cengage Learning . p. 343 . ISBN 0 - 547 - 12532 - 1 . Jump up ^ Martin and Jean Norgate , Geography Department , Portsmouth University ( 2008 ) . `` Old
Cumbria Gazetteer , black lead mine , Seathwaite '' . Archived from the original on 7 January 2009 . Retrieved 19 May 2008 . CS1 maint : Multiple names :
authors list ( link ) Jump up ^ Alfred Wainwright ( 2005 ) . A Pictorial Guide to the Lakeland Fells , Western Fells . ISBN 0 - 7112 - 2460 - 9 . Jump up ^ ``
Graphite from the Plumbago Mine , Borrowdale , England '' . Department of Physics at Michigan Technological University .
</item 11>

<item 12>
Pencil
Archived from the original on 5 March 2016 . Retrieved 5 October 2015 . Jump up ^ Bennett , Howard J. ( 26 November 2014 ) . `` Ever wondered about the lead in
pencils ? '' . The Washington Post . ISSN 0190 - 8286 . Archived from the original on 6 November 2015 . Retrieved 5 October 2015 . Jump up ^ `` Pencil
swallowing : MedlinePlus Medical Encyclopedia '' . www.nlm.nih.gov . Archived from the original on 6 October 2015 . Retrieved 5 October 2015 . Jump up ^ ``
graphite pencils The Weekend Historian '' . umeshmadan.wordpress.com . Archived from the original on 7 October 2015 . Retrieved 5 October 2015 . Jump up ^ ``
Origins of the Pencil ( Circa 1500 -- 1565 ) : HistoryofInformation.com '' . www.historyofinformation.com . Retrieved 2016 - 10 - 29 .
</item 12>

<item 13>
Pencil
Retrieved 23 July 2009 . Jump up ^ `` Pencils , paint and pottery can give you lead poisoning '' . Life . 73 ( 1 ) : 46 . 7 July 1972 . Jump up ^ `` The HB
Graphite Grading Scale '' . Pencils.com . Archived from the original on 21 March 2012 . Retrieved 14 March 2012 . Jump up ^ Petroski , 1990 , `` Appendix A Jump
up ^ `` Staedtler Pencil , video '' . Archived from the original on 21 January 2013 . Retrieved 23 July 2009 . Staedtler.com Jump up ^ Petroski , 1990 Jump up ^
`` Derwent Manufacturing Process '' . Pencils.co.uk . Archived from the original on 17 May 2013 . Retrieved 23 July 2009 . Jump up ^ `` Archived copy '' .
Archived from the original on 6 February 2017 . Retrieved 5 February 2017 .
</item 13>

<item 14>
Pencil
It is a type of pencil where many short pencil tips are housed in a cartridge - style plastic holder . A blunt tip is removed by pulling it from the writing end
of the body and re-inserting it into the open - ended bottom of the body , thereby pushing a new tip to the top . Plastic pencils Invented by Harold Grossman
for Empire Pencil Company in 1967 and subsequently improved upon by Arthur D. Little for Empire from 1969 through the early 1970s ; the plastic pencil was
commercialised by Empire as the `` EPCON '' Pencil . These pencils were co-extruded , extruding a plasticised graphite mix within a wood - composite core .
Health Residual graphite from a pencil stick is not poisonous , and graphite is harmless if consumed . Although lead has not been used for writing since
antiquity , lead poisoning from pencils was not uncommon . Until the middle of the 20th century the paint used for the outer coating could contain high
concentrations of lead , and this could be ingested when the pencil was sucked or chewed . Manufacture The lead of the pencil is a mix of finely ground graphite
and clay powders .
</item 14>

<item 15>
Pencil
Manufacture The lead of the pencil is a mix of finely ground graphite and clay powders . Before the two substances are mixed , they are separately cleaned of
foreign matter and dried in a manner that creates large square cakes . Once the cakes have fully dried , the graphite and the clay squares are mixed together
using water . The amount of clay content added to the graphite depends on the intended pencil hardness ( lower proportions of clay makes the core softer ) , and
the amount of time spent on grinding the mixture determines the quality of the lead . The mixture is then shaped into long spaghetti - like strings ,
straightened , dried , cut , and then tempered in a kiln . The resulting strings are dipped in oil or molten wax , which seeps into the tiny holes of the
material and allows for the smooth writing ability of the pencil . A juniper or incense - cedar plank with several long parallel grooves is cut to fashion a ``
slat , '' and the graphite / clay strings are inserted into the grooves . Another grooved plank is glued on top , and the whole assembly is then cut into
individual pencils , which are then varnished or painted .
</item 15>

<item 16>
Pencil
Their concept involved the hollowing out of a stick of juniper wood . Shortly thereafter , a superior technique was discovered : two wooden halves were carved ,
a graphite stick inserted , and the halves then glued together -- essentially the same method in use to this day . New pencils from graphite powder , and
graphite and clay The first attempt to manufacture graphite sticks from powdered graphite was in Nuremberg , Germany , in 1662 . It used a mixture of graphite ,
sulphur , and antimony . English and German pencils were not available to the French during the Napoleonic Wars ; France , under naval blockade imposed by Great
Britain , was unable to import the pure graphite sticks from the British Grey Knotts mines -- the only known source in the world . France was also unable to
import the inferior German graphite pencil substitute . It took the efforts of an officer in Napoleon 's army to change this . In 1795 , Nicolas - Jacques Conté
discovered a method of mixing powdered graphite with clay and forming the mixture into rods that were then fired in a kiln . By varying the ratio of graphite to
clay , the hardness of the graphite rod could also be varied .
</item 16>

<item 17>
Pencil
Joseph Dixon , an inventor and entrepreneur involved with the Tantiusques granite mine in Sturbridge , Massachusetts , developed a means to mass - produce
pencils . By 1870 , The Joseph Dixon Crucible Company was the world 's largest dealer and consumer of graphite and later became the contemporary Dixon
Ticonderoga pencil and art supplies company . By the end of the 19th century , over 240,000 pencils were used each day in the US . The favoured timber for
pencils was Red Cedar as it was aromatic and did not splinter when sharpened . In the early 20th century supplies of Red Cedar were dwindling so that pencil
manufacturers were forced to recycle the wood from cedar fences and barns to maintain supply . One effect of this was that `` during World War II rotary pencil
sharpeners were outlawed in Britain because they wasted so much scarce lead and wood , and pencils had to be sharpened in the more conservative manner -- with
knives . '' It was soon discovered that Incense cedar , when dyed and perfumed to resemble Red Cedar , was a suitable alternative and most pencils today are
made from this timber which is grown in managed forests .
</item 17>

<item 18>
Pencil
Though the archetypal pencil was an artist 's brush , the stylus , a thin metal stick used for scratching in papyrus or wax tablets , was used extensively by
the Romans and for palm - leaf manuscripts . Discovery of graphite deposit As a technique for drawing , the closest predecesor to the pencil was Silverpoint
until in 1565 ( some sources say as early as 1500 ) , a large deposit of graphite was discovered on the approach to Grey Knotts from the hamlet of Seathwaite in
Borrowdale parish , Cumbria , England . This particular deposit of graphite was extremely pure and solid , and it could easily be sawn into sticks . It remains
the only large - scale deposit of graphite ever found in this solid form . Chemistry was in its infancy and the substance was thought to be a form of lead .
Consequently , it was called plumbago ( Latin for `` lead ore '' ) .
</item 18>

<item 19>
Pencil
www.historyofinformation.com . Retrieved 2016 - 10 - 29 . Jump up ^ `` Lead Facts - Uses , Properties , Element Pb , Plumbing , Pipes , Weights '' .
www.sciencekids.co.nz . Archived from the original on 30 October 2016 . Retrieved 29 October 2016 . Jump up ^ `` Keswick Pencil Museum '' . Pencilmuseum.co.uk .
Archived from the original on 3 August 2009 . Retrieved 23 July 2009 . Jump up ^ Douglas Harper ( 27 June 2012 ) . `` pencil '' . Online Etymology Dictionary .
Archived from the original on 23 August 2012 . Retrieved 27 June 2012 . Jump up ^ `` Who invented the pencil ? '' . Rocket City Space Pioneers . Archived from
the original on 2011 - 10 - 22 . Jump up ^ `` Timeline Outline ViewEra : 1500 - 1550 '' . Historyofscience.com . Retrieved 18 August 2012 . Jump up ^ `` Pencil
'' .
</item 19>

<item 20>
Pencil
Contents ( hide ) 1 History 1.1 Camel 's hair pencil 1.2 Discovery of graphite deposit 1.3 Wood holders added 1.4 New pencils from graphite powder , and
graphite and clay 1.5 The pencil in America 1.6 Eraser attached 1.7 Pencil extenders 2 Types 2.1 By marking material 2.2 By use 2.3 By shape 2.4 By size 2.5 By
manufacture 3 Health 4 Manufacture 5 Grading and classification 5.1 Pencil hardness test 6 External colour and shape of pencils 7 Notable pencil users 8
Manufacturers 9 See also 10 References 11 Bibliography 12 Further reading 13 External links History Old Soviet colored pencils with box ( circa 1959 ) Camel 's
hair pencil Pencil , from Old French pincel , from Latin penicillus a `` little tail '' ( see penis ; pincellus is Latin from the post-classical period )
originally referred to an artist 's fine brush of camel hair , also used for writing before modern lead or chalk pencils .
</item 20>
=== END ITEM id=abe4f1e450f47c6b ===

=== ITEM id=a1b75196ea548252 ===
Gold sentences and facts:
Sentence 0: John Kingsley "Joe" Orton (1 January 1933 – 9 August 1967) was an English playwright and author.
  Fact 0.0: John Kingsley Orton, known as Joe Orton, was born on 1 January 1933.
  Fact 0.1: Joe Orton died on 9 August 1967.
  Fact 0.2: Joe Orton was an English playwright.
  Fact 0.3: Joe Orton was an English author.
Sentence 1:  His public career was short but prolific, lasting from 1964 until his death three years later.
  Fact 1.0: Joe Orton's public career was short but prolific.
  Fact 1.1: Joe Orton's public career lasted from 1964 until his death.
  Fact 1.2: Joe Orton died three years after his public career began in 1964.
Sentence 2:  During this brief period he shocked, outraged, and amused audiences with his scandalous black comedies.
  Fact 2.0: During his brief public career, Joe Orton shocked audiences with his scandalous black comedies.
  Fact 2.1: During his brief public career, Joe Orton outraged audiences with his scandalous black comedies.
  Fact 2.2: During his brief public career, Joe Orton amused audiences with his scandalous black comedies.
Sentence 3:  The adjective "Ortonesque" is sometimes used to refer to work characterised by a similarly dark yet farcical cynicism.
  Fact 3.0: The adjective 'Ortonesque' is sometimes used to refer to work characterised by a dark yet farcical cynicism.
  Fact 3.1: The cynicism is similarly dark yet farcical.
Sentence 4: Henry James, OM ((1843--)15 1843 – (1916--)28 1916 ) was an American author regarded as a key transitional figure between literary realism and literary modernism, and is considered by many to be among the greatest novelists in the English language.
  Fact 4.0: Henry James, OM, was an American author.
  Fact 4.1: Henry James was born in 1843.
  Fact 4.2: Henry James died in 1916.
  Fact 4.3: Henry James was regarded as a key transitional figure between literary realism and literary modernism.
  Fact 4.4: Henry James is considered by many to be among the greatest novelists in the English language.
Sentence 5:  He was the son of Henry James, Sr. and the brother of renowned philosopher and psychologist William James and diarist Alice James.
  Fact 5.0: Henry James was the son of Henry James, Sr.
  Fact 5.1: Henry James was the brother of the renowned philosopher and psychologist William James.
  Fact 5.2: Henry James was the brother of diarist Alice James.

Retrieved items:
<item 1>
Edgar Allan Poe’s humorous “A Predicament,” originally “The Scythe of Time,” parodies Gothic sensation tales and is often paired with “How to Write a Blackwood
Article.” British writer Michael Moorcock (born 1939), famed for Elric, wrote the science-fiction novels *Behold the Man* (expanded from a 1966 novella; title
from John’s Gospel), *The Final Programme*, *The Warlord of the Air* (1971; an
</item 1>

<item 2>
The Ruffian on the Stair
The Ruffian On the Stair is a play by British playwright Joe Orton which was first broadcast on BBC Radio in August 1964.

 It is an unsympathetic yet comedic one-act portrayal of working class England, as played out by a couple and a mysterious young man who toys with their lives.

 It was based on "The Boy Hairdresser", a novel by Orton and his lover Kenneth Halliwell.

 The title and play are based on a few lines from poet and dramatist William Ernest Henley: "Madam Life's a piece in bloom, / Death goes dogging everywhere: /
She's the tenant of the room, / He's the ruffian on the stair."

 "Ruffian" is not as renowned as other works such as "Loot" and "What the Butler Saw", but it is still staged on occasion.
</item 2>

<item 3>
Tatsuhiro Oshiro
Tatsuhiro Ōshiro (大城 立裕 , Ōshiro Tatsuhiro , born 19 September 1925) is a Japanese novelist and playwright.

 He was awarded the Akutagawa Prize in 1967 for his novella of the same year, "The Cocktail Party", which has been adapted for the stage and made into a film.

 Ōshiro has also been an innovator of the traditional Ryukyuan narrative dance form known as kumi odori.

 Having added twenty new pieces to the repertoire, Ōshiro is credited as having "single-handedly revived the genre that originated in the 18th century" by
incorporating Okinawa shibai (dramas in the Okinawan language) and distinctive rhythms to construct a fluid, hybrid cultural identity.

 His writings have been noted for making Okinawan culture and history accessible to Japanese readership, while his more popular works have been critically
praised for "offering an acute perspective on the psychological and moral implications of war and military occupation."
</item 3>

<item 4>
Oscar Wilde’s philosophical novel *The Picture of Dorian Gray* first appeared in 1890; its magazine editor secretly cut about 500 words. Reviewers condemned it,
and Wilde defended the work before revising it for book publication. Its handsome, wealthy Victorian hero loves Sibyl Vane and is influenced by artist Basil and
cynical Lord Henry. Adaptations include Danish (1910) and German (1917) silent films, a 1945 MGM film starring Hurd Hatfield
</item 4>

<item 5>
The entries survey literature, theatre, film, music, and curiosities: French Decadence favored artifice and excess; Camus staged Dostoyevsky’s *The Possessed*
in 1959; Algren won the 1950 National Book Award; Poe satirized Gothic fiction; Moorcock wrote Elric and science-fiction novels; Nin’s diaries and erotica
appeared partly posthumously. Wilde’s *Dorian Gray* faced censorship and condemnation. Verne’s
</item 5>

<item 6>
James Poe
James Poe (October 4, 1921 – January 24, 1980) was an American film and television screenwriter.

 He is best known for his work on the movies "Around the World in 80 Days" for which he jointly won an Academy Award in 1956, "Cat on a Hot Tin Roof", "Summer
and Smoke", "Lilies of the Field", and "They Shoot Horses, Don't They?

".
</item 6>

<item 7>
The Henry James Review
The Henry James Review is a triannual peer-reviewed academic journal established in 1979 and is the official publication of the Henry James Society.

 It is dedicated to the scholarly, critical, and theoretical study of the American writer Henry James.

 Each issue focuses on a specific theme of interest and seeks to promote understanding and study of James' contributions.

 The journal is published by the Johns Hopkins University Press and the current editor-in-chief is Susan M. Griffin (University of Louisville).
</item 7>

<item 8>
Lionel Snell
Ramsey Dukes is the current and most well-known pen name of Lionel Snell, a contemporary English magician, publisher and author on magic and philosophy.

 He has also under the pen names Lemuel Johnston.

 Angerford and Lea, Adamai Philotunus and Per Anum Ad Astra.

 His regular satirical column "The Satanist's Diary" was published in the magazine "Aquarian Arrow" during the 1980s and early 1990s under the pen name The Hon
Hugo C StJ l'Estrange and included a multitude of other pen names as contributors.
</item 8>

<item 9>
Simon Bent
Simon Bent is a British screenwriter and playwright, notable for work including BBC TV drama "" (2006), the screenplay for the feature film "Christie Malry's
Own Double-Entry" (2000), and the Joe Orton biographical play "Prick Up Your Ears" based on John Lahr's book.
</item 9>

<item 10>
The Decadent Movement, originating in late-19th-century France, prized excess, artificiality, perversion, skepticism, and creativity over nature and logic; key
examples include Rops and Huysmans’s *Against Nature*. In 1959 Camus adapted Dostoyevsky’s *The Possessed*, directing an acclaimed, technically ambitious
four-hour production. Ionesco, a Romanian-French absurdist playwright, explored human insignificance in works including *The Lesson*, *
</item 10>

<item 11>
Dorian Gray (disambiguation)
Dorian Gray is the main character of the novel "The Picture of Dorian Gray" (1890) by Oscar Wilde.
</item 11>

<item 12>
Henry James
Henry James, OM ((1843--)15 1843 – (1916--)28 1916 ) was an American author regarded as a key transitional figure between literary realism and literary
modernism, and is considered by many to be among the greatest novelists in the English language.

 He was the son of Henry James, Sr. and the brother of renowned philosopher and psychologist William James and diarist Alice James.
</item 12>

<item 13>
The Padlock
The Padlock is a two-act 'afterpiece' opera by Charles Dibdin.

 The text was by Isaac Bickerstaffe.

 It debuted in 1768 at the Drury Lane Theatre in London as a companion piece to "The Earl of Warwick".

 It partnered other plays before a run of six performances in tandem with "The Fatal Discovery" by John Home.

 "The Padlock" was a success, largely due to Dibdin's portrayal of Mungo, a blackface caricature of a black servant from the West Indies.

 The company took the production to the United States the next year, where a portrayal by Lewis Hallam, Jr. as Mungo met with even greater accolades.

 The libretto was first published in London in 1768 (?)

 and in Dublin in 1775.

 The play remained in regular circulation in the U.S. as late as 1843.

 It was revived by the Old Vic Company in London and on tour in the UK in 1979 in a new orchestration by Don Fraser and played in a double-bill with Garrick's
"Miss In Her Teens".
</item 13>

<item 14>
Joe Orton
John Kingsley "Joe" Orton (1 January 1933 – 9 August 1967) was an English playwright and author.

 His public career was short but prolific, lasting from 1964 until his death three years later.

 During this brief period he shocked, outraged, and amused audiences with his scandalous black comedies.

 The adjective "Ortonesque" is sometimes used to refer to work characterised by a similarly dark yet farcical cynicism.
</item 14>

<item 15>
Prick Up Your Ears
Prick Up Your Ears is a 1987 British film, directed by Stephen Frears, about the playwright Joe Orton and his lover Kenneth Halliwell.

 The screenplay was written by Alan Bennett, based on the biography by John Lahr.

 The film stars Gary Oldman as Orton, Alfred Molina as Halliwell, Wallace Shawn as Lahr and Vanessa Redgrave as Peggy Ramsay.
</item 15>

<item 16>
John Eric Holmes
John Eric Holmes M.D. (February 16, 1930 – March 20, 2010) was an associate professor of neurology at the University of Southern California School of Medicine,
an author and promoter of fantasy role-playing games, a noted fan and enthusiast of Edgar Rice Burroughs, and an American writer of non-fiction, fantasy and
science fiction.

 His father, Wilfred "Jasper" Holmes was also a writer of adventure stories under the pen name Alec Hudson.

 His writings appeared under his full name and under variants such as Eric Holmes and J. Eric Holmes and the pen name Sidney Leland.
</item 16>

<item 17>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 17>

<item 18>
Prick Up Your Ears (play)
Prick Up Your Ears is a play by Simon Bent, based on the life of playwright Joe Orton.

 Produced by Sonia Friedman it opened at the Comedy Theatre in London's West End on 30 September 2009 following previews from 17 September.

 It starred Chris New as Joe Orton and Matt Lucas as Orton's lover and murderer, Kenneth Halliwell.
</item 18>

<item 19>
What the Butler Saw (play)
What the Butler Saw is a farce written by the English playwright Joe Orton.

 It was premièred at the Queen's Theatre in London on 5 March 1969.

 It was Orton's final play and the second to be performed after his death, following "Funeral Games" in 1968.
</item 19>

<item 20>
John Updike
John Hoyer Updike (March 18, 1932 – January 27, 2009) was an American novelist, poet, short story writer, art critic, and literary critic.

 One of only three writers to win the Pulitzer Prize for Fiction more than once (the others were Booth Tarkington and William Faulkner), Updike published more
than twenty novels, more than a dozen short-story collections, as well as poetry, art and literary criticism and children's books during his career.
</item 20>
=== END ITEM id=a1b75196ea548252 ===

=== ITEM id=fa9cf6e5ae2acfed ===
Gold sentences and facts:
Sentence 0: Originally an ordinary man by the name of Nick Chopper ( the name first appearing in The Marvelous Land of Oz ) , the Tin Woodman used to make his living chopping down trees in the forests of Oz , as his father had before him . The Wicked Witch of the East enchanted his axe to prevent him from marrying his sweetheart , after being bribed by the lazy old woman who kept the Munchkin maiden as a servant , and did not wish to lose her . ( In a later book of the series , The Tin Woodman of Oz , the woman is said to be the Witch 's servant , and it is the Witch herself who decides to enchant Nick 's axe . ) The enchanted axe chopped off his limbs , one by one . Each time he lost a limb , Ku - Klip the tinsmith replaced it with a prosthetic limb made of tin . Finally , nothing was left of him but tin . However , Ku - Klip neglected to replace his heart . Once Nick Chopper was made entirely of tin , he was no longer able to love the lady he had fallen for .
  Fact 0.0: Nick Chopper was originally an ordinary man.
  Fact 0.1: The name Nick Chopper first appears in The Marvelous Land of Oz.
  Fact 0.2: Nick Chopper used to make his living chopping down trees in the forests of Oz.
  Fact 0.3: Nick Chopper's father had also chopped down trees in the forests of Oz.
  Fact 0.4: The Wicked Witch of the East enchanted Nick Chopper's axe to prevent him from marrying his sweetheart.
  Fact 0.5: The Wicked Witch of the East was bribed to do this by the lazy old woman who kept the Munchkin maiden as a servant.
  Fact 0.6: The lazy old woman did not wish to lose the Munchkin maiden servant.
  Fact 0.7: In a later book of the series, The Tin Woodman of Oz, the woman is said to be the Witch's servant.
  Fact 0.8: In The Tin Woodman of Oz, the Witch herself decides to enchant Nick's axe.
  Fact 0.9: The enchanted axe chopped off Nick Chopper's limbs one by one.
  Fact 0.10: Each time Nick lost a limb, Ku-Klip the tinsmith replaced it with a prosthetic limb made of tin.
  Fact 0.11: Finally, nothing was left of Nick Chopper but tin.
  Fact 0.12: Ku-Klip neglected to replace Nick Chopper's heart.
  Fact 0.13: Once Nick Chopper was made entirely of tin, he was no longer able to love the lady he had fallen for.
Sentence 1: In The Wonderful Wizard of Oz , Dorothy Gale befriends the Tin Woodman after they find him rusted in the forest , as he was caught in rain , and use his oil can to release him . He follows her to the Emerald City to get a heart from The Wizard . They are joined on their adventure by the Scarecrow and the Cowardly Lion . The Wizard sends Dorothy and her friends to the Winkie Country to kill the Wicked Witch of the West . The Tin Woodman 's axe proves useful in this journey , both for chopping wood to create a bridge or raft as needed , and for chopping the heads off animals that threaten the party . When the Winged monkeys are sent by the Witch of the West against the group , they throw the Tin Woodman from a great height , damaging him badly . However Winkie Tinsmiths are able to repair him after the death of the Witch .
  Fact 1.0: In The Wonderful Wizard of Oz, Dorothy Gale befriends the Tin Woodman.
  Fact 1.1: Dorothy and her friends find the Tin Woodman rusted in the forest.
  Fact 1.2: The Tin Woodman was caught in rain.
  Fact 1.3: Dorothy uses the Tin Woodman's oil can to release him.
  Fact 1.4: The Tin Woodman follows Dorothy to the Emerald City to get a heart from the Wizard.
  Fact 1.5: The Scarecrow and the Cowardly Lion join Dorothy and the Tin Woodman on their adventure.
  Fact 1.6: The Wizard sends Dorothy and her friends to the Winkie Country to kill the Wicked Witch of the West.
  Fact 1.7: The Tin Woodman's axe proves useful on this journey for chopping wood to create a bridge or raft as needed.
  Fact 1.8: The Tin Woodman's axe is useful for chopping the heads off animals that threaten the party.
  Fact 1.9: The Winged Monkeys are sent by the Witch of the West against the group.
  Fact 1.10: The Winged Monkeys throw the Tin Woodman from a great height.
  Fact 1.11: The fall damages the Tin Woodman badly.
  Fact 1.12: Winkie Tinsmiths are able to repair the Tin Woodman after the death of the Witch.
Sentence 2: His desire for a heart notably contrasts with the Scarecrow 's desire for brains , reflecting a common debate between the relative importance of the mind and the emotions . This occasions philosophical debate between the two friends as to why their own choices are superior ; neither convinces the other , and Dorothy , listening , is unable to decide which one is right . Symbolically , because they remain with Dorothy throughout her quest , she is provided with both and need not select . The Tin Woodman states unequivocally that he has neither heart nor brain , but cares nothing for the loss of his brain . Towards the end of the novel , though , Glinda praises his brain as not quite that of the Scarecrow 's .
  Fact 2.0: The Tin Woodman's desire for a heart notably contrasts with the Scarecrow's desire for brains.
  Fact 2.1: The contrast reflects a common debate between the relative importance of the mind and the emotions.
  Fact 2.2: The two friends have a philosophical debate about why their own choices are superior.
  Fact 2.3: Neither friend convinces the other in that debate.
  Fact 2.4: Dorothy, listening, is unable to decide which one is right.
  Fact 2.5: Symbolically, because the Tin Woodman and the Scarecrow remain with Dorothy throughout her quest, she is provided with both a heart and a brain and need not select.
  Fact 2.6: The Tin Woodman states unequivocally that he has neither heart nor brain.
  Fact 2.7: The Tin Woodman cares nothing for the loss of his brain.
  Fact 2.8: Towards the end of the novel, Glinda praises the Tin Woodman's brain.
  Fact 2.9: Glinda says the Tin Woodman's brain is not quite that of the Scarecrow.

Retrieved items:
<item 1>
Tin Woodman
) Ruth Plumly Thompson The Royal Book of Oz ( 1921 ) Kabumpo in Oz ( 1922 ) The Cowardly Lion of Oz ( 1923 ) Grampa in Oz ( 1924 ) The Lost King of Oz ( 1925 )
The Hungry Tiger of Oz ( 1926 ) The Gnome King of Oz ( 1927 ) The Giant Horse of Oz ( 1928 ) Jack Pumpkinhead of Oz ( 1929 ) The Yellow Knight of Oz ( 1930 )
Pirates in Oz ( 1931 ) The Purple Prince of Oz ( 1932 ) Ojo in Oz ( 1933 ) Speedy in Oz ( 1934 ) The Wishing Horse of Oz ( 1935 ) Captain Salt in Oz ( 1936 )
Handy Mandy in Oz ( 1937 ) The Silver Princess in Oz ( 1938 ) Ozoplaning with the Wizard of Oz ( 1939 ) Others The Wonder City of Oz ( 1940 ) The Scalawagons of
Oz ( 1941 ) Lucky Bucky in Oz ( 1942 ) The Magical Mimics in Oz ( 1946 ) The Shaggy Man of Oz (
</item 1>

<item 2>
Tin Woodman
One passage in The Road to Oz , by Baum himself , wherein the Woodman attends Ozma 's birthday party accompanied by a Winkie band playing a song called `` There
's No Plate Like Tin , '' strongly implies that this is the case . Another explanation may be that the Woodman is chiefly made of tin , with iron joints ; in
some of the illustrations , his joints are a different color from the rest of his body . In Alexander Volkov 's Russian adaptation of The Wonderful Wizard of Oz
, Volkov avoided this problem by the translation of `` The Tin Woodman '' as the `` Iron Woodchopper '' . The Tin Woodman appeared in most of the Oz books that
followed . He is a major character in the comic page Baum wrote with Walt McDougall in 1904 - 05 , Queer Visitors from the Marvelous Land of Oz . In Ozma of Oz
, he commands Princess Ozma 's army , and is briefly turned into a tin whistle . In Dorothy and the Wizard in Oz , he serves as defense counsel in the trial of
Eureka .
</item 2>

<item 3>
Tin Woodman
The movie shows him moving through a colorful Oz city with his brand - new mechanical heart , before meeting a reddish female Tin Woman ( or robot ? ) to whom
he gives the heart . She proceeds to cruelly play with the heart . An internet - collaboration , CG animated feature based on Baum 's book The Tin Woodman of Oz
was produced by A : M Films , and completed in 2009 . In 2010 , Whitestone Motion Pictures produced a 23 - minute live - action short film , Heartless : The
Story of the Tin Man . The film is based on the book The Tin Woodman of Oz , where Woot the Wanderer visits the Tin Man and asks how he came to be made of tin .
In the film , the Tin Man appears to be more steam - or coal - powered . His chest cavity is covered by a door which reads `` Pedudoe Tin Co . '' but this is a
reference to the workings of the film company , and not a reference to any Oz book or material . The movie was made available for free viewing online and free
downloading of its soundtrack .
</item 3>

<item 4>
Tin Woodman
The movie was made available for free viewing online and free downloading of its soundtrack . In the 2013 prequel , Oz the Great and Powerful , although the Tin
Woodman does not physically appear , the film introduces his creator , the Master Tinker , portrayed by Bill Cobbs . Tin Man appears in the animated film
Legends of Oz : Dorothy 's Return ( which is based on Dorothy of Oz ) , voiced by Kelsey Grammer . The Woodsman , a 2012 stage play written by James Ortiz with
music by Edward W. Hardy , tells the backstory of the Tin Man , using puppetry , movement , and music . The play has received multiple Off Broadway productions
, and won a 2016 Obie Award for Ortiz 's puppet design . In the TV series Emerald City , the Tin Woodman equivalent is Jack ( Gerran Howell ) , a friend of the
enigmatic Tip , who helps ' him ' escape from his imprisonment by a witch . When it is revealed that Tip is actually a girl whose true identity was suppressed
by a potion , her strained emotional state causes her to push Jack over a balcony after he kisses her .
</item 4>

<item 5>
Tin Woodman
We get to know the Tin Man 's father and the creators of the Scarecrow and learn more about Munchkinland . Jump up ^ Zoe Beery , `` The Tin Man of Oz Gets a
Refit in ' The Woodsman ' '' , The Village Voice , May 24 , 2016 . Jump up ^ Ranjit S. Dighe , ed . The Historian 's Wizard of Oz : Reading L. Frank Baum 's
Classic as a Political and Monetary Allegory ( 2002 ) Jump up ^ Archie Green , Tin Men ( 2006 ) Jump up ^ Gretchen Ritter , `` Silver slippers and a golden cap
: L. Frank Baum 's The Wonderful Wizard of Oz and historical memory in American politics '' Journal of American Studies ( August 1997 ) vol. 31 , no . 2 , 171 -
203 . Jump up ^ Swartz , Oz p 34 Clanton , Gene . Populism : The Humane Preference in America , 1890 - 1900 ( 1991 ) Culver , Stuart . `` Growing Up in Oz . ''
</item 5>

<item 6>
Tin Woodman
To prevent himself from completely becoming tin , Stanum seeks out help from Zelena ( now the Wicked Witch of the West ) at the Emerald City of Oz . Zelena
agrees to help him seek out the Crimson Heart , which can save him . During their quest , Stanum tells Zelena that she does n't have to be lonely but she is
doing her best to deny his advice . Suddenly , a lion comes of nowhere to attack Stanum , and Zelena uses her magic to make the lion go away ( at this point the
lion has become as Zelena would put it , cowardly ) . When they finally arrived to the location of the Crimson Heart , the two learned that the only way to make
it work is through the absorption of another person 's magic . Unfortunately Zelena 's actions and selfish greed for magic causes her to betray Stanum , whom
she suspect was aligned with Dorothy by keeping the Crimson Heart for herself , leaving Stanum to transform into the Tin Man permanently . Some time later ,
when Robin Hood arrives in Oz in the episode `` Heart of Gold '' , the Tin Man is seen on the side of the Yellow Brick Road , torn apart .
</item 6>

<item 7>
Tin Woodman
Toward the end , he hugged the Wizard ( Joel Grey ) saying to him `` Thank you from the bottom of my heart ! '' . In 1996 , they made a cartoon animated The Oz
Kids . He has a son named Tin Boy . Like his father he can cut wood with his ax . And he has to be careful with water and snow or he 'll be rust . His voice
played by Andy Milder . Hiroki Tsujiai from Ultra Maniac dresses as the Tin Man in the costume party . James Kall portrayed the Tin Man in the 2001 ABC
miniseries Life with Judy Garland : Me and My Shadows . The Muppet Gonzo plays a similar role , the Tin Thing , in 2005 's television film The Muppets ' Wizard
of Oz . In this version , he is the Wicked Witch 's research assistant , transformed into a robot to prevent him wanting a day off to marry Camilla . Gonzo 's
other role is himself . He appears at the end of this film in the Muppets ' show .
</item 7>

<item 8>
Tin Woodman
`` Following the Yellow Brick Road : How the United States Adopted the Gold Standard '' Economic Perspectives . Volume : 26 . Issue : 2 . 2002 . also online
here Ziaukas , Tim . `` 100 Years of Oz : Baum 's ' Wizard of Oz ' as Gilded Age Public Relations '' in Public Relations Quarterly , Fall 1998 The Wonderful
Wizard of Oz Canonical books L. Frank Baum The Wonderful Wizard of Oz ( 1900 ) The Marvelous Land of Oz ( 1904 ) Ozma of Oz ( 1907 ) Dorothy and the Wizard in
Oz ( 1908 ) The Road to Oz ( 1909 ) The Emerald City of Oz ( 1910 ) The Patchwork Girl of Oz ( 1913 ) Tik - Tok of Oz ( 1914 ) The Scarecrow of Oz ( 1915 )
Rinkitink in Oz ( 1916 ) The Lost Princess of Oz ( 1917 ) The Tin Woodman of Oz ( 1918 ) The Magic of Oz ( 1919 ) Glinda of Oz ( 1920 ) Ruth Plumly Thompson The
Royal Book of Oz ( 1921 ) Kabumpo in Oz
</item 8>

<item 9>
Tin Woodman
The Wizard turns out to be a `` humbug '' and can only provide a placebo heart made of silk and filled with sawdust . However , this is enough to please the Tin
Woodman , who , with or without a heart , was all along the most tender and emotional of Dorothy 's companions ( just as the Scarecrow was the wisest and the
Cowardly Lion the bravest ) . When he accidentally crushes an insect , he is grief - stricken and , ironically , claims that he must be careful about such
things , while those with hearts do not need such care . This tenderness remains with him throughout the series , as in The Patchwork Girl of Oz , where he
refuses to let a butterfly be maimed for the casting of a spell . When Dorothy returns home to her farm in Kansas , the Tin Woodman returns to the Winkie
Country to rule as emperor . Later , he has his subjects construct a palace made entirely of tin -- from the architecture all the way down to the flowers in the
garden . Baum emphasized that the Tin Woodman remains alive , in contrast to the windup mechanical man Tik - Tok Dorothy meets in a later book .
</item 9>

<item 10>
Tin Woodman
In the musical adaptation of Wicked the Tin Man is revealed to be Boq , a Munchkin whom Nessarose , the Wicked Witch of the East , fell in love with when they
were at school together . When she discovered his heart belonged to Glinda , she botched a spell that was meant to make him fall in love with her by taking his
heart , but instead shrunk his heart to nothing by taking it away without ' giving ' it to Nessa . To save his life , Elphaba , the Wicked Witch of the West ,
was forced to turn him into tin . Not understanding her reasons , he pursues Elphaba with a single - minded vengeance for his current form . The Tin Man 's
humble origin in the novel conflicts with his having been the aristocratic Boq . In Oz Squad , Nick was shown in a sexual relationship with `` Rebecca Eastwitch
'' in order to get closer to Nimmie Amee and attempt to elope with her .
</item 10>

<item 11>
Tin Woodman
( 1987 ) The Wonderful Galaxy of Oz ( 1990 ) Twister ( 1994 ) The Dark Tower IV : Wizard and Glass ( 1997 ) Tin Man ( 2007 ) Dorothy Must Die ( 2014 ) The
Wicked Will Rise ( 2015 ) The Wicked Years Wicked Son of a Witch A Lion Among Men Out of Oz Wicked ( musical ) Characters Others Rainbow Road to Oz MÄR The
Wizard of Oz ( pinball ) The Wizard of Oz ( arcade game ) Related The International Wizard of Oz Club The Baum Bugle Portal The Wicked Years by Gregory Maguire
Books Wicked Son of a Witch A Lion Among Men Out of Oz Characters Elphaba Glinda Wizard of Oz Boq Nessarose Stage adaptation Wicked awards and nominations album
Songs `` No One Mourns the Wicked '' `` Dear Old Shiz '' `` The Wizard and I '' `` What is this Feeling ? ''
</item 11>

<item 12>
Tin Woodman
) The Magical Mimics in Oz ( 1946 ) The Shaggy Man of Oz ( 1949 ) The Hidden Valley of Oz ( 1951 ) Merry Go Round in Oz ( 1963 ) Yankee in Oz ( 1972 ) The
Enchanted Island of Oz ( 1976 ) The Forbidden Fountain of Oz ( 1980 ) The Ozmapolitan of Oz ( 1986 ) The Wicked Witch of Oz ( 1993 ) The Giant Garden of Oz (
1993 ) The Runaway in Oz ( 1995 ) The Rundelstone of Oz ( 2000 ) The Emerald Wand of Oz ( 2005 ) Trouble Under Oz ( 2006 ) Alternate Dorothy of Oz ( 1989 )
Locations and elements Land of Oz Emerald City Munchkin Country Gillikin Country Winkie Country Quadling Country Yellow brick road Oogaboo Deadly Desert
Nonestica Forest of Burzee Land of Ev Merryland Mo Ix Nome Kingdom Noland Ruby slippers Silver Shoes The Oz Film Manufacturing Company Characters Dorothy Gale
Toto Princess Ozma The Wizard of Oz Scarecrow Tin Woodman Cowardly Lion Jack Pumpkinhead Tik - Tok Sawhorse Trot Hungry Tiger
</item 12>

<item 13>
Tin Woodman
) Ozland ( 2014 ) Guardians of Oz ( 2015 ) Tom and Jerry : Back to Oz ( 2016 ) Stage The Wizard of Oz ( 1902 ) The Woggle - Bug ( 1905 ) The Tik - Tok Man of Oz
( 1913 ) The Wizard of Oz ( 1942 ) The Wiz ( 1974 ) The Marvelous Land of Oz ( 1981 ) The Wizard of Oz ( 1987 ) The Wonderful Wizard of Oz ( 2000 ) The Wizard
of Oz ( 2011 ) The Woodsman ( 2012 ) Television Tales of the Wizard of Oz ( 1961 ) Off to See the Wizard ( 1967 ) The Wonderful Wizard of Oz ( 1986 ) The Wizard
of Oz ( 1990 ) The Oz Kids ( 1996 ) Lost in Oz ( 2002 ) Once Upon a Time ( since 2011 ) The Wiz Live !
</item 13>

<item 14>
Tin Woodman
They built a story around them , added Dorothy , and added a series of lessons to the effect that everyone possesses the resources they need ( such as brains ,
a heart and courage ) if only they had self - confidence . The Wonderful Wizard of Oz was a children 's book , of course , but as Baum warned in the preface ,
it was a `` modernized '' fairy tale as well . The Tin Man -- the human turned into a machine -- was a common feature in political cartoons and in
advertisements in the 1890s . Indeed , he had been part of European folk art for 300 years . In political interpretations of The Wonderful Wizard of Oz , the
Tin Woodman is supposedly described as a worker , dehumanized by industrialization . The Tin Woodman little by little lost his natural body and had it replaced
by metal ; so he has lost his heart and can not move without the help of farmers ( represented by the Scarecrow ) ; in reality he has a strong sense of
cooperation and love , which needs only an infusion of self - confidence to be awakened . In the 1890s many argued that to secure a political revolution a
coalition of Farmers and Workers was needed .
</item 14>

<item 15>
Tin Woodman
the Scarecrow of Oz ( 1914 ) The Wizard of Oz ( 1925 ) The Wizard of Oz ( 1933 ) The Wizard of Oz ( 1939 ) Return to Oz ( 1964 ) The Wonderful Land of Oz ( 1969
) Ayşecik ve Sihirli Cüceler Rüyalar Ülkesinde ( 1971 ) Journey Back to Oz ( 1974 ) The Wonderful Wizard of Oz ( 1975 ) The Wiz ( 1978 ) The Wizard of Oz ( 1982
) Return to Oz ( 1985 ) Dorothy Meets Ozma of Oz ( 1987 ) The Dreamer of Oz : The L. Frank Baum Story ( 1990 ) Lion of Oz ( 2000 ) The Muppets ' Wizard of Oz (
2005 ) Tom and Jerry and the Wizard of Oz ( 2011 ) Dorothy and the Witches of Oz ( 2011 ) After the Wizard ( 2011 ) Oz the Great and Powerful ( 2013 ) Legends
of Oz : Dorothy 's Return ( 2014 ) Ozland ( 2014 ) Guardians of Oz ( 2015 ) Tom and Jerry :
</item 15>

<item 16>
Tin Woodman
( In a later book of the series , The Tin Woodman of Oz , the woman is said to be the Witch 's servant , and it is the Witch herself who decides to enchant Nick
's axe . ) The enchanted axe chopped off his limbs , one by one . Each time he lost a limb , Ku - Klip the tinsmith replaced it with a prosthetic limb made of
tin . Finally , nothing was left of him but tin . However , Ku - Klip neglected to replace his heart . Once Nick Chopper was made entirely of tin , he was no
longer able to love the lady he had fallen for . In The Wonderful Wizard of Oz , Dorothy Gale befriends the Tin Woodman after they find him rusted in the forest
, as he was caught in rain , and use his oil can to release him . He follows her to the Emerald City to get a heart from The Wizard . They are joined on their
adventure by the Scarecrow and the Cowardly Lion . The Wizard sends Dorothy and her friends to the Winkie Country to kill the Wicked Witch of the West .
</item 16>

<item 17>
Tin Woodman
Other notable actors who have played the Tin Woodman include Oliver Hardy in a 1925 silent version of The Wizard of Oz directed by and starring Larry Semon , in
which a villainous farmhand briefly fell into a tin pile and emerged as a `` Tin Woodsman '' ( sic ) . In subsequent scenes the tin was removed and he became ``
Knight of the Garter '' . In the 1960 television adaptation of The Land of Oz , he was played by vaudeville comedian Gil Lamb ; in the 1969 film , The Wonderful
Land of Oz he was played by Al Joseph ; and in the 1985 film Return to Oz , he was played by Deep Roy , a little person who was able to fit inside a costume
that looked nearly identical to John R. Neill 's artwork . In the 1961 animated TV series , Tales of the Wizard of Oz and its sequel , the 1964 NBC animated
television special Return to Oz , the Tin Man ( here named Rusty ) was voiced by Larry D. Mann . In the 1970s , the Tin Woodman appeared in a series of short
animated educational films about heart health from Joleron Productions .
</item 17>

<item 18>
Tin Woodman
When they get to the heart , Zelena picks it up and felt some of her magic draining . When Zelena claims that Dorothy Gale put Stanum up to this task , Stanum
commented that he never met Dorothy . He also stated that Zelena once claimed on the day they met that she would be happy being a normal human . As Stanum fully
turns to tin and is unable to move , Zelena takes the box containing the Crystal Heart and leaves while telling Stanum that perhaps Dorothy will meet Stanum and
free him . Modern works ( edit ) This article gives self - sourcing examples without describing their significance in the context of the article . Please help
improve this article by adding citations to reliable sources that describe the examples ' significance , and by removing less pertinent examples . Unsourced or
poorly sourced material may be challenged or removed . ( November 2017 ) ( Learn how and when to remove this template message ) The song `` Country Robot / A
Letter to Dorothy '' by The Incredible Moses Leroy is written from the Tin Man 's perspective ; it includes the lyrics `` You gave me oil , I was a rusty load /
You even helped me find my heart . ''
</item 18>

<item 19>
Tin Woodman
The Tin Woodman 's axe proves useful in this journey , both for chopping wood to create a bridge or raft as needed , and for chopping the heads off animals that
threaten the party . When the Winged monkeys are sent by the Witch of the West against the group , they throw the Tin Woodman from a great height , damaging him
badly . However Winkie Tinsmiths are able to repair him after the death of the Witch . His desire for a heart notably contrasts with the Scarecrow 's desire for
brains , reflecting a common debate between the relative importance of the mind and the emotions . This occasions philosophical debate between the two friends
as to why their own choices are superior ; neither convinces the other , and Dorothy , listening , is unable to decide which one is right . Symbolically ,
because they remain with Dorothy throughout her quest , she is provided with both and need not select . The Tin Woodman states unequivocally that he has neither
heart nor brain , but cares nothing for the loss of his brain . Towards the end of the novel , though , Glinda praises his brain as not quite that of the
Scarecrow 's .
</item 19>

<item 20>
Tin Woodman
2011 ) The Wiz Live ! ( 2015 ) Lost In Oz ( 2015 ) Emerald City ( 2017 ) Dorothy and the Wizard of Oz ( 2017 ) Comics Queer Visitors from the Marvelous Land of
Oz ( 1904 -- 05 ) Adventures in Oz ( 1986 -- 92 ) The Enchanted Apples of Oz ( 1986 ) Oz Squad ( 1991 ) Lost Girls ( 1991 -- 92 ) Oz ( 1994 ) Dorothy of Oz (
2006 ) The Wonderful Wizard of Oz ( 2009 ) Video games The Wizard of Oz ( 1993 ) The Wizard of Oz : Beyond the Yellow Brick Road ( 2008 ) Emerald City
Confidential ( 2009 ) Parodies The Wozard of Iz Os Trapalhões eo Mágico de Oróz The Wonderful Wizard of Ha 's Wizard of Odd Reimagining The Wizard of Mars (
1965 ) Hunter ( 1973 ) Zardoz ( 1974 ) Oz ( 1976 ) The Number of the Beast ( 1980 ) A Barnstormer in Oz ( 1982 ) The Wizard of A.I.D.S.
</item 20>
=== END ITEM id=fa9cf6e5ae2acfed ===

=== ITEM id=2ae6e986da4a3a1e ===
Gold sentences and facts:
Sentence 0: Remember the Titans is a 2000 American sports film produced by Jerry Bruckheimer and directed by Boaz Yakin.
  Fact 0.0: Remember the Titans is a 2000 American sports film
  Fact 0.1: Remember the Titans was produced by Jerry Bruckheimer
  Fact 0.2: Remember the Titans was directed by Boaz Yakin
Sentence 1: My Favorite Martian is a 1999 American science fiction comedy film starring Christopher Lloyd, Jeff Daniels, Daryl Hannah, Elizabeth Hurley, Wallace Shawn and Ray Walston, based on the 1960s television series of the same name in which Walston starred.
  Fact 1.0: My Favorite Martian is a 1999 American science fiction comedy film
  Fact 1.1: My Favorite Martian stars Christopher Lloyd
  Fact 1.2: My Favorite Martian stars Jeff Daniels
  Fact 1.3: My Favorite Martian stars Daryl Hannah
  Fact 1.4: My Favorite Martian stars Elizabeth Hurley
  Fact 1.5: My Favorite Martian stars Wallace Shawn
  Fact 1.6: My Favorite Martian stars Ray Walston
  Fact 1.7: My Favorite Martian is based on the 1960s television series of the same name
  Fact 1.8: Ray Walston starred in the 1960s television series My Favorite Martian
Sentence 2:  The film grossed $36.8 million domestically against a budget of $65 million.
  Fact 2.0: The film (My Favorite Martian) grossed $36.8 million domestically
  Fact 2.1: The film (My Favorite Martian) had a budget of $65 million

Retrieved items:
<item 1>
Titan A.E.
Titan A.E. is a 2000 American animated science fiction film directed by Don Bluth and Gary Goldman.

 Its title refers to the spacecraft central to the plot, with "A.E." meaning "After Earth".

 It stars Matt Damon, Bill Pullman, John Leguizamo, Nathan Lane, Janeane Garofalo and Drew Barrymore.

 The film's animation technique combines traditional hand-drawn animation and extensive use of computer generated imagery.

 Its working title was "Planet Ice".

 It was theatrically released on June 16, 2000, by 20th Century Fox and was the final film for Fox Animation Studios.

 The film grossed $36.8 million on a $75–$90 million budget, making a $100-million loss for the studio.
</item 1>

<item 2>
My Favorite Martian (film)
My Favorite Martian is a 1999 American science fiction comedy film starring Christopher Lloyd, Jeff Daniels, Daryl Hannah, Elizabeth Hurley, Wallace Shawn and
Ray Walston, based on the 1960s television series of the same name in which Walston starred.

 It was directed by Donald Petrie and written by Sherri Stoner and Deanna Oliver, based on the television series created by John L. Greene.

 Creatures were created by Amalgamated Dynamics from designs by Jordu Schell.

 The film grossed $36.8 million domestically against a budget of $65 million.
</item 2>

<item 3>
Underdog (film)
Underdog is a 2007 American family superhero comedy film based on the 1960s cartoon series of the same name.

 Directed by Frederik Du Chau and written by Joe Piscatella, Adam Rifkin, and Craig A. Williams, the film stars Jim Belushi, Peter Dinklage, John Slattery, and
Patrick Warburton with the voice talents of Jason Lee, Amy Adams, and Brad Garrett.

 Unlike the TV series, the Underdog character is portrayed as a regular dog rather than an anthropomorphic one.

 Underdog, voiced by Jason Lee, was played by a lemon beagle named Leo sporting a red sweater and a blue cape.

 The film grossed $65.3 million worldwide.
</item 3>

<item 4>
Honey, I Blew Up the Kid
Honey, I Blew Up the Kid is a 1992 American comedy science fiction film and the sequel to the 1989 film "Honey, I Shrunk the Kids".

 Directed by Randal Kleiser and released by Walt Disney Pictures, the film stars Rick Moranis, Marcia Strassman, Robert Oliveri and Amy O'Neill, who reprise
their roles as Wayne, Diane, Nick, and Amy Szalinski respectively, as well as newcomer Keri Russell as Mandy Park, Nick's love interest and babysitter of Adam,
the Szalinskis' new two-year-old son, whose accidental exposure to Wayne's new industrial-sized growth machine causes him to gradually grow to enormous size.

 Made only three years after "Honey, I Shrunk the Kids", this film is set five years after the events depicted in the previous film.

 It was filmed in 1991.
</item 4>

<item 5>
Managed Money
Managed Money is a 1934 short comedy film directed by Charles Lamont.

 The film stars Frank Coghlan Jr. and Shirley Temple.

 It was also known as "Frolics of Youth" and "Measured Money".

 This was the second film in which Temple starred as Mary Lou.

 The film tells the story of Sonny and Sid prospecting for gold to pay for their military academy education.

 Sonny's sister, Mary Lou stows away in the back of their car.

 Eventually, they meet an inventor who helps them financially.
</item 5>

<item 6>
Million Dollar Arm
Million Dollar Arm is a 2014 American biographical sports drama film directed by Craig Gillespie and produced by Walt Disney Pictures from a screenplay written
by Thomas McCarthy.

 The film is based on the true story of baseball pitchers Rinku Singh and Dinesh Patel who were discovered by sports agent J. B. Bernstein after winning a
reality show competition.
</item 6>

<item 7>
Remember the Titans
Remember the Titans is a 2000 American sports film produced by Jerry Bruckheimer and directed by Boaz Yakin.

 The screenplay, written by Gregory Allen Howard, is based on the true story of African-American coach Herman Boone, portrayed by Denzel Washington, and his
attempt to integrate the T. C. Williams High School football team in Alexandria, Virginia, in 1971.

 Will Patton portrays Bill Yoast, Boone's assistant coach.

 Real-life athletes Gerry Bertier and Julius Campbell are portrayed by Ryan Hurst and Wood Harris, respectively.
</item 7>

<item 8>
Thank God It's Friday (film)
Thank God It's Friday is a 1978 American musical comedy film directed by Robert Klane and produced by Motown Productions and Casablanca FilmWorks for Columbia
Pictures (whose torch-holding mascot, in a specially produced animation, dances to disco music before the opening credits).

 Produced at the height of the disco craze, the film features The Commodores performing "Too Hot ta Trot", and Donna Summer performing "Last Dance", which won
the Academy Award for Best Song in 1978.

 The film features an early performance by Jeff Goldblum and the first major screen appearance by Debra Winger.

 The film also features Terri Nunn who would go on to fame in the 1980s new wave group Berlin.
</item 8>

<item 9>
McFarland, USA
McFarland, USA (also known as McFarland) is a 2015 American sports drama film directed by Niki Caro, produced by Mark Ciardi and Gordon Gray, written by
Christopher Cleveland, Bettina Gilois and Grant Thompson with music composed by Antônio Pinto.

 The film was co-produced by Walt Disney Pictures and Mayhem Pictures.

 Based on the true story of a 1987 cross country team from a mainly Latino high school in McFarland, California, the film stars Kevin Costner as Jim White, the
school's coach, who leads the team to win a state championship.

 The film also stars Maria Bello and Morgan Saylor.
</item 9>

<item 10>
Mercury Rising
Mercury Rising is a 1998 American political action thriller film starring Bruce Willis and Alec Baldwin.

 Directed by Harold Becker, the movie is based on Ryne Douglas Pearson's 1996 novel originally published as "Simple Simon".

 Willis plays Art Jeffries, an undercover FBI agent who protects a 9-year-old boy with autism who is targeted by government assassins after he cracks a top
secret government code.
</item 10>

<item 11>
Just Friends
Just Friends is a 2005 American romantic comedy film directed by Roger Kumble, written by Adam 'Tex' Davis and starring Ryan Reynolds, Amy Smart, Anna Faris,
Chris Klein and Christopher Marquette.

 The plot focuses on a formerly overweight high school nerd (Reynolds) who attempts to free himself from the friend zone after reconnecting with his lifelong
crush and best friend (Smart) while visiting his hometown for Christmas.
</item 11>

<item 12>
Freebie and the Bean
Freebie and the Bean is a 1974 American action-comedy film about two off-beat police detectives who wreak havoc in San Francisco attempting to bring down a
local organized crime boss.

 The picture, a precursor to the buddy cop film genre popularized a decade later, stars James Caan, Alan Arkin, Loretta Swit and Valerie Harper.

 Harper was nominated for the Golden Globe for New Star of the Year for playing the Hispanic wife of Alan Arkin.

 The film was directed by Richard Rush.

 An article in Rolling Stone magazine alleged that Stanley Kubrick called "Freebie and the Bean" the best film of 1974.

 Arkin and Caan would not appear in another movie together until the 2008 film adaptation of "Get Smart".
</item 12>

<item 13>
List of accolades received by The Hurt Locker
Summit Entertainment then released "The Hurt Locker" to more screens.

 The film grossed $49.2 million worldwide, and was a success against its budget of $15 million.
</item 13>

<item 14>
Somebody Up There Likes Me (1956 film)
Somebody Up There Likes Me is a 1956 American drama film based on the life of middleweight boxing legend Rocky Graziano.

 Joseph Ruttenberg was awarded a 1956 Oscar in the category of Best Cinematography (Black and White).

 The film also won the Oscar for Best Art Direction (Cedric Gibbons, Malcolm F. Brown, Edwin B. Willis, F. Keogh Gleason).

 It was directed by Robert Wise.
</item 14>

<item 15>
List of American films of 2004
A list of American films released in 2004. "

Million Dollar Baby" won the 2004 Academy Award for Best Picture and "Crash" won the 2005 Academy Award for Best Picture. "

The Aviator" won the BAFTA Award for Best Film and the Golden Globe Award for Best Motion Picture – Drama. "

Sideways" won the Golden Globe Award for Best Motion Picture – Musical or Comedy and the Satellite Award for Best Film – Musical or Comedy. "

Hotel Rwanda" won the Satellite Award for Best Film – Drama.
</item 15>

<item 16>
Reunion (1989 film)
The story is centred on the "enchanted friendship" of two teenagers in 1933 Germany.

 Hans Strauss (Christien Anholt) is the son of a Jewish doctor and Konradin Von Lohenburg (Samuel West) is from an aristocratic family.

 The background is the rise of Nazism.

 Jason Robards plays the older Hans in the 1970s as he prepares to travel to Germany for the first time since the 1930s.

 The film was shot on location in Berlin, New York and Stuttgart.

 "Reunion" was nominated for a Golden Palm at the 1989 Cannes Film Festival.
</item 16>

<item 17>
Tom Cruise filmography
Tom Cruise is an American actor and producer who made his film debut with a minor role in the 1981 romantic drama "Endless Love".

 Two years later he made his breakthrough by starring in the romantic comedy "Risky Business" (1983), which garnered Cruise his first nomination for the Golden
Globe Award for Best Actor – Motion Picture Musical or Comedy.

 In 1986, Cruise played a fighter pilot in the Tony Scott-directed action drama "Top Gun" (the highest-grossing film that year), and also starred opposite Paul
Newman in the Martin Scorsese-directed drama "The Color of Money".

 Two years later he played opposite Dustin Hoffman in the Academy Award for Best Picture-winning drama "Rain Man" (1988), and also appeared in the Golden
Raspberry Award for Worst Picture-winning romantic drama "Cocktail" (1988).

 In doing so Cruise became the first and only person as of 2014 to star in a Best Picture Oscar winner and a Worst Picture Razzie winner in the same year.
</item 17>

<item 18>
Heavyweights
Heavyweights is a 1995 American comedy-drama film directed by Steven Brill and written by Brill with Judd Apatow.

 The film centers around a fat camp for kids that is taken over by a fitness guru named Tony Perkis (Ben Stiller).
</item 18>

<item 19>
Lay the Favorite
Lay the Favorite (promoted as Lay the Favourite in the UK) is a 2012 American comedy-drama film starring Bruce Willis, Rebecca Hall, Catherine Zeta-Jones and
Joshua Jackson.

 Based on Beth Raymer's memoir of the same title, the film follows a young, free-spirited woman as she journeys through the legal and illegal world of sports
gambling.

 The film was directed by Stephen Frears.
</item 19>

<item 20>
Superman Returns
Superman Returns is a 2006 American superhero film directed and produced by Bryan Singer.

 It is based on the DC Comics character Superman and serves as an homage sequel to the motion pictures "Superman" (1978) and "Superman II" (1980), while
ignoring the events of "Superman III" (1983) and "" (1987).

 The film stars Brandon Routh as Clark Kent/Superman, Kate Bosworth as Lois Lane, Kevin Spacey as Lex Luthor, with James Marsden, Frank Langella, and Parker
Posey.

 The film tells the story of the title character returning to Earth after a five-year absence.

 He finds that his love interest Lois Lane has moved on with her life, and that his archenemy Lex Luthor is plotting a scheme that will destroy Superman and the
world.
</item 20>
=== END ITEM id=2ae6e986da4a3a1e ===
