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

=== ITEM id=e24103646a79c389 ===
Gold sentences and facts:
Sentence 0: Draft lotteries were conducted again in 1970 ( for those born in 1951 ) and from 1971 to 1975 ( for 1952 to 1956 births ) . The draft numbers issued in 1972 were never used the next year to call for induction into service , because the last call was December 7 and authority to induct expired on June 30 , 1973 .
  Fact 0.0: Draft lotteries were conducted again in 1970 for men born in 1951.
  Fact 0.1: Draft lotteries were conducted from 1971 to 1975 for men born from 1952 to 1956.
  Fact 0.2: The draft numbers issued in 1972 were never used the next year to call men for induction into service.
  Fact 0.3: The last call for induction was on December 7.
  Fact 0.4: Authority to induct expired on June 30, 1973.
Sentence 1: On December 1 , 1969 , the Selective Service System of the United States conducted two lotteries to determine the order of call to military service in the Vietnam War for men born from 1944 to 1950 . These lotteries occurred during a period of conscription from just before World War II to 1973 . It was the first time a lottery system had been used to select men for military service since 1942 .
  Fact 1.0: On December 1, 1969, the Selective Service System of the United States conducted two lotteries.
  Fact 1.1: The 1969 lotteries determined the order of call to military service in the Vietnam War.
  Fact 1.2: The 1969 lotteries were for men born from 1944 to 1950.
  Fact 1.3: The 1969 lotteries occurred during a period of conscription from just before World War II to 1973.
  Fact 1.4: The 1969 lotteries were the first time a lottery system had been used to select men for military service since 1942.

Retrieved items:
<item 1>
Draft lottery (1969)
Due to the heavy demand for military personnel , the United States required more than what the regular military could provide , causing the acceleration of the
draft . Between 1965 and 1972 the draft provided 2,215,000 service members to the U.S. military . Previously in the United States , during the War of 1812 ,
President Madison established a commission to recommend the best ways to raise military manpower ; to keep the draft or to institute a volunteer army . After
much debate within the Nixon administration and Congress , it was decided that an all - volunteer force was affordable , feasible , and would enhance the nation
's security . President Richard Nixon issued an executive order prescribing regulations for random selection by the United States Selective Service on November
26 , 1969 . In the 1960s anti-war movements started to occur in the U.S. , mainly among those on college campuses and in more leftist circles , especially those
who embraced the `` hippie '' lifestyle . College students were entitled to a deferment ( 2 - S status ) but were subject to the draft if they dropped out or
graduated . In 1967 , the number of U.S.
</item 1>

<item 2>
Draft lottery (1969)
The draft numbers issued in 1972 were never used the next year to call for induction into service , because the last call was December 7 and authority to induct
expired on June 30 , 1973 . The 1972 to 1975 lottery numbers were used to call some men born 1953 to 1956 for physical exams . The highest number called for a
physical was 215 ( for tables 1970 through 1976 ) . Origins and consequences ( edit ) The reason for the 1969 draft was to add personnel to a war to stop the
spread of communism in Vietnam . After World War II , Japan left Vietnamese Emperor Bao Dai in command . Ho Chi Minh , another Vietnamese leader , saw this as
an opportunity to strike and took over Hanoi . Ho Chi Minh then set up the Democratic Republic of Vietnam . Emperor Bo , in the South , set up the Vietnam State
with Saigon as the capital . Ho Chi Minh was basing his political structure off of the communist states such as Russia while Emperor Bao Dai in the south wanted
a Vietnam that was modeled after the west , like the United States .
</item 2>

<item 3>
Draft lottery (1969)
Draft lottery ( 1969 ) - wikipedia Draft lottery ( 1969 ) Jump to : navigation , search This article includes a list of references , but its sources remain
unclear because it has insufficient inline citations . Please help to improve this article by introducing more precise citations . ( October 2017 ) ( Learn how
and when to remove this template message ) Representative Alexander Pirnie ( R - NY ) drawing the first number . On December 1 , 1969 , the Selective Service
System of the United States conducted two lotteries to determine the order of call to military service in the Vietnam War for men born from 1944 to 1950 . These
lotteries occurred during a period of conscription from just before World War II to 1973 . It was the first time a lottery system had been used to select men
for military service since 1942 . The lottery numbers assigned in December 1969 were used during calendar year 1970 both to call for induction and to call for
physical examination , a preliminary call covering more men .
</item 3>

<item 4>
Draft lottery (1969)
Jump up ^ 91st U.S. Congress . `` AN ACT To amend the Military Selective Service Act of 1967 ... '' ( pdf ) . United States Government Printing Office . ( Pub.
L. 91 -- 124 , 83 Stat. 220 , enacted November 26 , 1969 ) Jump up ^ Peters , Gerhard ; Woolley , John T. `` Richard Nixon : `` Executive Order 11497 - Amending
the Selective Service Regulations to Prescribe Random Selection , '' November 26 , 1969 `` . The American Presidency Project . University of California - Santa
Barbara . ^ Jump up to : `` Vietnam War Protests - Vietnam War - HISTORY.com '' . HISTORY.com . Retrieved 2017 - 12 - 05 . Jump up ^
https://www.nytimes.com/1984/09/02/us/college-enrollment-linked-to-vietnam-war.html , https://timesmachine.nytimes.com/timesmachine/1967/03/19/107186611.pdf
Jump up ^ Fisher , Anthony C. ( 1969 ) .
</item 4>

<item 5>
Draft lottery (1969)
The 1969 draft lottery only encouraged resentment of the Vietnam War and the draft . It strengthened the anti-war movement , and all over the United States ,
people decried discrimination by the draft system `` against low - education , low - income , underprivileged members of society '' . The draft lottery had
social and economic consequences because it generated resistance to military service and the resisters , draft evaders or `` draft dodgers '' , were generally
young , well - educated , healthy men . The fear of military service in Vietnam influenced many young men born in the late 1940s to join the National Guard .
These young men were aware that the National Guard would be unlikely to send its soldiers to Vietnam . Many men were unable to join the National Guard , even
though they had passed their physicals , because many state National Guards had long waiting lists just to enlist . Still others chose legal sanctions such as
imprisonment , either showing their disapproval by burning their draft cards or draft letters , or simply not presenting themselves for the military service
test . Others left the country , commonly moving to Canada .
</item 5>

<item 6>
Draft lottery (1969)
In 1967 , the number of U.S. military personnel in Vietnam was around 500,000 . The war was costing the U.S. $25 billion a year , and many of the young men
drafted were being sent to a war they wanted no part of . Martin Luther King Jr. also started to support the anti-war movement on the grounds of it being
immoral and the amount of African Americans that were being killed . November 15 , 1969 marked the largest anti war movement in the history of the United States
. This protest featured many anti-war political speakers and popular singers of the time . Many people at the time saw Richard Nixon as a liar ; when he took
office , he claimed that he would begin troop withdrawals from Vietnam immediately . After ten months of being in office , the president had yet to start
withdrawals , anyone and the people felt lied to . Later , president Nixon claimed to have been watching sports as the anti-war demonstration took place outside
the White House . The 1970s were a time of turmoil in the United States , beginning with the civil rights movement which set the standards for practices by the
anti-war movement .
</item 6>

<item 7>
Draft lottery (1969)
had only committed around 800 personnel to train and outfit the South Vietnamese . In 1961 , the John F. Kennedy administration started working under the ``
Domino Theory , '' which stated that if South Vietnam was to fall to the North , then other places in southeast Asia were to become vulnerable to the communists
as well . This caused President Kennedy to begin sending additional American soldiers to Vietnam . By 1962 , there were around 9,000 personnel in Vietnam . In
1963 , a coup was organized by South Vietnamese generals which resulted in the death of Diem . President Lyndon B. Johnson increased U.S. personnel in Vietnam
due to the political instability in the country . In August 1964 , two U.S. warships were attacked by North Vietnamese torpedo boats . Johnson issued an attack
order against North Vietnam , and Congress passed a motion which gave him more authority over military decisions . In 1965 , President Johnson had sent 82,000
troops to Vietnam , and his officials wanted another 175,000 .
</item 7>

<item 8>
Draft lottery (1969)
Last modified 2009 - 03 - 24 . Confirmed 2011 - 05 - 26 . -- contemporary news stories , images of Official Orders ( call to physical exam , call to report ) ,
lottery results , Draft Board classifications , Vietnam troop levels , induction statistics 1917 -- 73 . David Lane ( 2003 ) . Introduction to Graphs : Clearing
Up the Draft with Graphs . Connexions. 18 July 2003 . Confirmed 2011 - 05 - 26 . -- list of draft ranks , additional analysis . Selective Service System ( 2009
) . The Vietnam Lotteries . SSS : History and Records . Last updated 2015 - 09 - 19 . Norton Starr ( 1997 ) . `` Nonrandom Risk : The 1970 Draft Lottery '' .
Journal of Statistics Education 5.2 ( 1997 ) . Confirmed 2011 - 05 - 26 . -- The online edition includes instructions for getting the data online and a lesson
plan for statistics class using the 1970 and 1971 draft lottery data .
</item 8>

<item 9>
Draft lottery (1969)
Others left the country , commonly moving to Canada . The number of American citizens who moved to Canada during the Vietnam war because of the draft is
estimated to be around 125,000 ; it is believed that about half returned to the United States after the Nixon era ( when the war was also over ) ( 1975 ) .
Modification ( edit ) Lottery procedure was improved the next year although public discontent continued to grow until `` authority to induct expired on June 30
, 1973 '' . In 1970 , covering 1951 birthdates for use during 1971 ( sometimes called the 1971 draft ) , scientists at the National Bureau of Standards prepared
78 random permutations of the numbers 1 to 366 using random numbers selected from published tables . From the 78 permutations , 25 were selected at random and
transcribed to calendars using 1 = January 1 , 2 = January 2 , ... 365 = December 31 . Those calendars were sealed in envelopes. 25 more permutations were
selected and sealed in 25 more envelopes without transcription to calendars . The two sets of 25 envelopes were furnished to the Selective Service System .
</item 9>

<item 10>
Draft lottery (1969)
( 1969 ) . `` The Cost of the Draft and the Cost of Ending the Draft '' . American Economic Review . 59 ( 3 ) . Jump up ^ Ifill , Gwen ( 13 February 1992 ) . ``
THE 1992 CAMPAIGN : New Hampshire ; Clinton Thanked Colonel in ' 69 For ' Saving Me From the Draft ' '' -- via NYTimes.com . ^ Jump up to : Rosenblatt , J.R. ;
Filliben , J.J. ( 1971 ) . `` Randomization and the Draft Lottery '' . Science . 171 : 306 -- 08 . doi : 10.1126 / science. 171.3968. 306 . Jump up ^ `` How the
U.S. Draft Works '' . HowStuffWorks. 2001 - 10 - 18 . Retrieved 2017 - 12 - 05 . External links ( edit ) Landscaper.net ( 2009 ) . The Military Draft and 1969
Draft Lottery for the Vietnam War . Last modified 2009 - 03 - 24 .
</item 10>
=== END ITEM id=e24103646a79c389 ===

=== ITEM id=4cb696c532ab2e52 ===
Gold sentences and facts:
Sentence 0: Drawing is one of the major forms of expression within the visual arts . It is generally concerned with the marking of lines and areas of tone onto paper / other material , where the accurate representation of the visual world is expressed upon a plane surface . Traditional drawings were monochrome , or at least had little colour , while modern colored - pencil drawings may approach or cross a boundary between drawing and painting . In Western terminology , drawing is distinct from painting , even though similar media often are employed in both tasks . Dry media , normally associated with drawing , such as chalk , may be used in pastel paintings . Drawing may be done with a liquid medium , applied with brushes or pens . Similar supports likewise can serve both : painting generally involves the application of liquid paint onto prepared canvas or panels , but sometimes an underdrawing is drawn first on that same support .
  Fact 0.0: Drawing is one of the major forms of expression within the visual arts.
  Fact 0.1: Drawing is generally concerned with the marking of lines and areas of tone onto paper or other material.
  Fact 0.2: In drawing, the accurate representation of the visual world is expressed upon a plane surface.
  Fact 0.3: Traditional drawings were monochrome, or at least had little colour.
  Fact 0.4: Modern colored-pencil drawings may approach or cross a boundary between drawing and painting.
  Fact 0.5: In Western terminology, drawing is distinct from painting.
  Fact 0.6: Drawing and painting can employ similar media even though they are distinct tasks.
  Fact 0.7: Dry media normally associated with drawing, such as chalk, may be used in pastel paintings.
  Fact 0.8: Drawing may be done with a liquid medium applied with brushes or pens.
  Fact 0.9: Similar supports can serve both drawing and painting.
  Fact 0.10: Painting generally involves the application of liquid paint onto prepared canvas or panels.
  Fact 0.11: Sometimes an underdrawing is drawn first on the same support that is later painted.

Retrieved items:
<item 1>
Drawing
The 7 Ps are : Perspective ( graphical ) Proportion ( see Proportion ( architecture ) and Body proportions ) Perception ( motivated by passion ) Position ( of
the drawer ) Placement ( on the page ) Planes Priority ( given to the parts of the drawing ) . See also ( edit ) Main article : Outline of drawing and drawings
Academy figure Architectural drawing Color theory Composition Contour drawing Diagram Digital illustration Engineering drawing Figure drawing Generative art (
computer - generated art ) GPS drawing Graphic design Illustration Multi-Sketch Pen Sketch ( drawing ) Subtractive drawing Technical drawing Traditional
animation Lettering template References ( edit ) Notes Jump up ^ www.sbctc.edu ( adapted ) . `` Module 6 : Media for 2 - D Art '' ( PDF ) . Saylor.org .
Retrieved 2 April 2012 . Jump up ^ `` the definition of draftsman '' . Retrieved 1 January 2017 . Jump up ^
http://www.ucl.ac.uk/medical-education/publications/Reprints2010/2010-PACA-ArtStudentsWhoCannotDraw.pdf Jump up ^ See grisaille and chiaroscuro ^ Jump up to :
Tversky , B ( 2011 ) .
</item 1>

<item 2>
Drawing
Jump up ^ Ruskin , John ( 1857 ) . The Elements of Drawing . Mineola , NY : Dover Publishcations Inc . Jump up ^ McManus , I.C. ; Chamberlain , R.S. ; Loo , P.
- K. ; Rankin , Q. ; Riley , H. ; Brunswick , N. ( 2010 ) . `` Art students who can not draw : exploring the relations between drawing ability , visual memory ,
accuracy of copying , and dyslexia '' ( PDF ) . Psychology of Aesthetics , Creativity and the Arts . 4 : 18 -- 30 . doi : 10.1037 / a0017335 . Jump up ^ Fayena
- Tawil , F. ; Kozbelt , A. ; Sitaras , S. ( 2011 ) . `` Think global , act local : A protocol analysis comparison of artists ' and nonartists ' cognitions ,
metacognitions , and evaluations while drawing '' . Psychology of Aesthetics , Creativity and the Arts . 5 : 135 -- 45 .
</item 2>

<item 3>
Drawing
Traditional drawings were monochrome , or at least had little colour , while modern colored - pencil drawings may approach or cross a boundary between drawing
and painting . In Western terminology , drawing is distinct from painting , even though similar media often are employed in both tasks . Dry media , normally
associated with drawing , such as chalk , may be used in pastel paintings . Drawing may be done with a liquid medium , applied with brushes or pens . Similar
supports likewise can serve both : painting generally involves the application of liquid paint onto prepared canvas or panels , but sometimes an underdrawing is
drawn first on that same support . Drawing is often exploratory , with considerable emphasis on observation , problem - solving and composition . Drawing is
also regularly used in preparation for a painting , further obfuscating their distinction . Drawings created for these purposes are called studies Madame
Palmyre with Her Dog , 1897 . Henri de Toulouse - Lautrec There are several categories of drawing , including figure drawing , cartooning , doodling , and free
hand .
</item 3>

<item 4>
Stone Age
Middle Paleolithic Blombos Cave List of Stone Age art Bird stone Bradshaw rock paintings Cairn Carved Stone Balls Cave paintings painting pigment Cup and ring
mark Geoglyph Golden hats Guardian stones Megalithic art Petroform Petroglyph Petrosomatoglyph Pictogram Rock art Stone carving Sculpture Statue menhir Stone
circle list British Isles and Brittany Venus figurines Burial Burial mounds Bowl barrow Round barrow Mound Builders culture U.S.
</item 4>

<item 5>
Drawing
The centuries have produced a canon of notable artists and draftsmen , each with their own distinct language of drawing , including : 14th , 15th and 16th :
Leonardo da Vinci Albrecht Dürer Hans Holbein the Younger Michelangelo Pisanello Raphael 17th : Claude Jacques de Gheyn II Guercino Nicolas Poussin Rembrandt
Peter Paul Rubens Pieter Saenredam 18th : François Boucher Jean - Honoré Fragonard Giovanni Battista Tiepolo Antoine Watteau 19th : Aubrey Beardsley Paul
Cézanne Jacques - Louis David Honoré Daumier Edgar Degas Théodore Géricault Francisco Goya Jean - Auguste - Dominique Ingres Pierre - Paul Prud'hon Odilon Redon
John Ruskin Georges Seurat Henri de Toulouse - Lautrec Vincent van Gogh 20th : Max Beckmann Jean Dubuffet M.C.
</item 5>

<item 6>
Drawing
Escher Arshile Gorky George Grosz Paul Klee Oscar Kokoschka Käthe Kollwitz Alfred Kubin André Masson Alphonse Mucha Jules Pascin Pablo Picasso Egon Schiele Jean
- Michel Basquiat Andy Warhol Frank Auerbach 21st : Tracey Emin Banksy Materials ( edit ) The medium is the means by which ink , pigment or color are delivered
onto the drawing surface . Most drawing media are either dry ( e.g. graphite , charcoal , pastels , Conté , silverpoint ) , or use a fluid solvent or carrier (
marker , pen and ink ) . Watercolor pencils can be used dry like ordinary pencils , then moistened with a wet brush to get various painterly effects . Very
rarely , artists have drawn with ( usually decoded ) invisible ink . Metalpoint drawing usually employs either of two metals : silver or lead . More rarely used
are gold , platinum , copper , brass , bronze , and tinpoint . Paper comes in a variety of different sizes and qualities , ranging from newspaper grade up to
high quality and relatively expensive paper sold as individual sheets .
</item 6>

<item 7>
Drawing
The exterior is termed the negative space , and can be as important in the representation as the figure . Objects placed in the background of the figure should
appear properly placed wherever they can be viewed . A study is a draft drawing that is made in preparation for a planned final image . Studies can be used to
determine the appearances of specific parts of the completed image , or for experimenting with the best approach for accomplishing the end goal . However a well
- crafted study can be a piece of art in its own right , and many hours of careful work can go into completing a study . Process ( edit ) A person drawing the
Barberini Faun in Munich Individuals display differences in their ability to produce visually accurate drawings . A visually accurate drawing is described as
being `` recognized as a particular object at a particular time and in a particular space , rendered with little addition of visual detail that can not be seen
in the object represented or with little deletion of visual detail '' . Investigative studies have aimed to explain the reasons why some individuals draw better
than others .
</item 7>

<item 8>
Drawing
This reproduces the effect of atmospheric haze , and cause the eye to focus primarily on objects drawn in the foreground . Chiaroscuro study drawing by William
- Adolphe Bouguereau Artistry ( edit ) The composition of the image is an important element in producing an interesting work of artistic merit . The artist
plans element placement in the art to communicate ideas and feelings with the viewer . The composition can determine the focus of the art , and result in a
harmonious whole that is aesthetically appealing and stimulating . The illumination of the subject is also a key element in creating an artistic piece , and the
interplay of light and shadow is a valuable method in the artist 's toolbox . The placement of the light sources can make a considerable difference in the type
of message that is being presented . Multiple light sources can wash out any wrinkles in a person 's face , for instance , and give a more youthful appearance .
In contrast , a single light source , such as harsh daylight , can serve to highlight any texture or interesting features . When drawing an object or figure ,
the skilled artist pays attention to both the area within the silhouette and what lies outside .
</item 8>

<item 9>
Drawing
There are also many drawing methods , such as line drawing , stippling , shading , the surrealist method of entopic graphomania ( in which dots are made at the
sites of impurities in a blank sheet of paper , and lines are then made between the dots ) , and tracing ( drawing on a translucent paper , such as tracing
paper , around the outline of preexisting shapes that show through the paper ) . A quick , unrefined drawing may be called a sketch . In fields outside art ,
technical drawings or plans of buildings , machinery , circuitry and other things are often called `` drawings '' even when they have been transferred to
another medium by printing . History ( edit ) Drawing in communication ( edit ) Drawing is one of the oldest forms of human expression , with evidence for its
existence preceding that of written communication . It is believed that drawing was used as a specialised form of communication before the invention of the
written language , demonstrated by the production of cave and rock paintings around 30,000 years ago ( Art of the Upper Paleolithic ) . These drawings , known
as pictograms , depicted objects and abstract concepts .
</item 9>

<item 10>
Drawing
Other tools used are circle compass , ruler , and set square . Fixative is used to prevent pencil and crayon marks from smudging . Drafting tape is used to
secure paper to drawing surface , and also to mask an area to keep it free of accidental marks , such as sprayed or spattered materials and washes . An easel or
slanted table is used to keep the drawing surface in a suitable position , which is generally more horizontal than the position used in painting . Technique (
edit ) Raphael , study for what became the Alba Madonna , with other sketches Antoine Watteau , trois crayons technique Almost all draftsmen use their hands and
fingers to apply the media , with the exception of some handicapped individuals who draw with their mouth or feet . Prior to working on an image , the artist
typically explores how various media work . They may try different drawing implements on practice sheets to determine value and texture , and how to apply the
implement to produce various effects . The artist 's choice of drawing strokes affects the appearance of the image . Pen and ink drawings often use hatching --
groups of parallel lines .
</item 10>

<item 11>
Drawing
These drawings , known as pictograms , depicted objects and abstract concepts . The sketches and paintings produced by Neolithic times were eventually stylised
and simplified in to symbol systems ( proto - writing ) and eventually into early writing systems . Drawing in manuscripts ( edit ) Before the widespread
availability of paper , 12th - century monks in European monasteries used intricate drawings to prepare illustrated , illuminated manuscripts on vellum and
parchment . Drawing has also been used extensively in the field of science , as a method of discovery , understanding and explanation . Drawing in science (
edit ) In 1616 , astronomer Galileo Galilei explained the changing phases of the moon through his observational telescopic drawings . In 1924 , geophysicist
Alfred Wegener used illustrations to visually demonstrate the origin of the continents . Drawing as artistic expression ( edit ) Drawing is used to express one
's creativity , and therefore has been prominent in the world of art . Throughout much of history , drawing was regarded as the foundation for artistic practice
. Initially , artists used and reused wooden tablets for the production of their drawings . Following the widespread availability of paper in the 14th century ,
the use of drawing in the arts increased .
</item 11>

<item 12>
Drawing
A similar effect can be achieved by drawing different tones close together . A light edge next to a dark background stands out to the eye , and almost appears
to float above the surface . Form and Proportion ( edit ) Proportions of the human body Measuring the dimensions of a subject while blocking in the drawing is
an important step in producing a realistic rendition of the subject . Tools such as a compass can be used to measure the angles of different sides . These
angles can be reproduced on the drawing surface and then rechecked to make sure they are accurate . Another form of measurement is to compare the relative sizes
of different parts of the subject with each other . A finger placed at a point along the drawing implement can be used to compare that dimension with other
parts of the image . A ruler can be used both as a straightedge and a device to compute proportions . Variation of proportion with age When attempting to draw a
complicated shape such as a human figure , it is helpful at first to represent the form with a set of primitive volumes . Almost any form can be represented by
some combination of the cube , sphere , cylinder , and cone .
</item 12>

<item 13>
Drawing
World - renowned artists such as Pablo Picasso , Andy Warhol and Jean - Michel Basquiat helped challenge the status quo , with drawing being very much at the
centre of their practice , and often re-interpreting traditional technique . Basquiat 's drawings were produced in many different mediums , most commonly ink ,
pencil , felt - tip or marker , and oil - stick , and he drew on any surface that came to hand , such as doors , clothing , refrigerators , walls and baseball
helmets . Modern - day artists such as Tracey Emin observe the legacy and importance of drawing , engraving and print making techniques in their vast array ,
passed down through millennia .
</item 13>

<item 14>
Drawing
`` Visualizing thought '' . Topics in Cognitive Science . 3 ( 3 ) : 499 -- 535 . doi : 10.1111 / j. 1756 - 8765.2010. 01113. x . Jump up ^ Farthing , S ( 2011 )
. `` The Bigger Picture of Drawing '' ( PDF ) . Jump up ^ http://ttd2011.pressible.org/files/2012/05/Thinking-through-Drawing_Practice-into-Knowledge.pdf Jump
up ^ Robinson , A ( 2009 ) . Writing and script : a very short introduction . New York : Oxford University Press . ^ Jump up to : Kovats , T ( 2005 ) . The
Drawing Book . London : Black Dog Publishing . Jump up ^ Walker , J. F ; Duff , L ; Davies , J ( 2005 ) . `` Old Manuals and New Pencils '' . Drawing - The
Process . Bristol : Intellect Books . Jump up ^ See the discussion on erasable drawing boards and ' tafeletten ' in van de Wetering , Ernst .
</item 14>

<item 15>
Drawing
5 : 135 -- 45 . doi : 10.1037 / a0021019 . Jump up ^ White , Susan D. ( 2006 ) . Draw Like da Vinci . London : Cassell Illustrated , pp. 42 -- 61 . ISBN
9781844034444 . Further reading Edwards , Betty . The New Drawing on the Right Side of the Brain , HarperCollins Publishers Ltd ; 3Rev Ed edition , 2001 , ISBN
978 - 0 - 00 - 711645 - 4 Brommer , Gerald F. Exploring Drawing . Worcester , Massachusetts : Davis Publications . 1988 . Bodley Gallery , New York , N.Y. ,
Modern master drawings , 1971 , OCLC 37498294 . Holcomb , M. ( 2009 ) . Pen and Parchment : Drawing in the Middle Ages . New York : The Metropolitan Museum of
Art . Hillberry , J.D. Drawing Realistic Textures in Pencil , North Light Books , 1999 , ISBN 0 - 89134 - 868 - 9 .
</item 15>

<item 16>
Drawing
Drawing - wikipedia Drawing Jump to : navigation , search For other uses , see Drawing ( disambiguation ) . Pen and wash lion by Rembrandt in the Louvre Drawing
is a form of visual art in which a person uses various drawing instruments to mark paper or another two - dimensional medium . Instruments include graphite
pencils , pen and ink , inked brushes , wax colored pencils , crayons , charcoal , chalk , pastels , various kinds of erasers , markers , styluses , various
metals ( such as silverpoint ) and electronic drawing . A drawing instrument releases a small amount of material onto a surface , leaving a visible mark . The
most common support for drawing is paper , although other materials , such as cardboard , plastic , leather , canvas , and board , may be used . Temporary
drawings may be made on a blackboard or whiteboard or indeed almost anything . The medium has been a popular and fundamental means of public expression
throughout human history . It is one of the simplest and most efficient means of communicating visual ideas . The wide availability of drawing instruments makes
drawing one of the most common artistic activities .
</item 16>

<item 17>
Drawing
At this point , drawing was commonly used as a tool for thought and investigation , acting as a study medium whilst artists were preparing for their final
pieces of work . The Renaissance brought about a great sophistication in drawing techniques , enabling artists to represent things more realistically than
before , and revealing an interest in geometry and philosophy . The invention of the first widely available form of photography led to a shift in the hierarchy
of the arts . Photography offered an alternative to drawing as a method for accurately representing visual phenomena , and traditional drawing practice was
given less emphasis as an essential skill for artists , particularly so in Western society . Example of a typical drawing by American artist and notable
draftsman , Jean - Michel Basquiat , Untitled ( Axe / Rene ) 1982 . Basquiat produced over 1500 drawings and pushed the boundaries of drawing in the late 20th -
century Notable artists and draftsmen ( edit ) Drawing became significant as an art form around the late 15th century , with artists and master engravers such
as Albrecht Dürer and Martin Schongauer ( c. 1448 - 1491 ) , the very first Northern engraver known by name .
</item 17>

<item 18>
Drawing
Look up drawing in Wiktionary , the free dictionary . Wikiversity has learning resources about Drawing Timeline of Drawing Development in Children On Drawing ,
an essay about the craft of drawing , by artist Norman Nason . Archived from the original on April 25 , 2012 . Art - Drawing http://www.drawingforall.net/
Drawing lessons Drawing Resources Line and Form ( 1900 ) by Walter Crane at Project Gutenberg Leonardo da Vinci : anatomical drawings from the Royal Library ,
Windsor Castle , exhibition catalog fully online as PDF from The Metropolitan Museum of Art ( a great drawing resource ) . Leonardo da Vinci , Master Draftsman
, exhibition catalog fully online as PDF from The Metropolitan Museum of Art ( a great drawing resource ) . Drawing in the Middle Ages A summary of how drawing
was used as part of the artistic process in the Middle Ages . ( hide ) Visual arts Architecture Art Ceramics Craft Drawing Design Painting Photography Public
art Sculpture Site - specific art Street art Computer art Filmmaking Printmaking List of artistic media GND : 4127900 - 1 NDL : 00561487 Retrieved from ``
https://en.wikipedia.org/w/index.
</item 18>

<item 19>
Drawing
Once these basic volumes have been assembled into a likeness , then the drawing can be refined into a more accurate and polished form . The lines of the
primitive volumes are removed and replaced by the final likeness . Drawing the underlying construction is a fundamental skill for representational art , and is
taught in many books and schools . Its correct application resolves most uncertainties about smaller details , and makes the final image look consistent . A
more refined art of figure drawing relies upon the artist possessing a deep understanding of anatomy and the human proportions . A trained artist is familiar
with the skeleton structure , joint location , muscle placement , tendon movement , and how the different parts work together during movement . This allows the
artist to render more natural poses that do not appear artificially stiff . The artist is also familiar with how the proportions vary depending on the age of
the subject , particularly when drawing a portrait . Two - point perspective drawing Perspective ( edit ) Linear perspective is a method of portraying objects
on a flat surface so that the dimensions shrink with distance . Each set of parallel , straight edges of any object , whether a building or a table , follows
lines that eventually converge at a vanishing point .
</item 19>

<item 20>
Drawing
The wide availability of drawing instruments makes drawing one of the most common artistic activities . In addition to its more artistic forms , drawing is
frequently used in commercial illustration , animation , architecture , engineering and technical drawing . A quick , freehand drawing , usually not intended as
a finished work , is sometimes called a sketch . An artist who practices or works in technical drawing may be called a drafter , draftsman or a draughtsman .
Contents ( hide ) 1 Overview 2 History 2.1 Drawing in communication 2.2 Drawing in manuscripts 2.3 Drawing in science 2.4 Drawing as artistic expression 3
Notable artists and draftsmen 4 Materials 5 Technique 6 Tone 7 Form and proportion 8 Perspective 9 Artistry 10 Process 11 Seven Ps of drawing 12 See also 13
References 14 External links Overview ( edit ) Galileo Galilei . Phases of the Moon . 1616 . Drawing is one of the major forms of expression within the visual
arts . It is generally concerned with the marking of lines and areas of tone onto paper / other material , where the accurate representation of the visual world
is expressed upon a plane surface .
</item 20>
=== END ITEM id=4cb696c532ab2e52 ===

=== ITEM id=daf9423725b2cb69 ===
Gold sentences and facts:
Sentence 0: There are several major additional characters introduced by the television series and numerous narrative details and the plotline differ radically from the source novel . For example , the planned Nazi pre-emptive nuclear strike on Japan , `` Operation Dandelion , '' is apparently being prevented only by Hitler 's personal refusal to authorise it , leading Heydrich and the faction demanding pre-emptive war to plot the Führer 's assassination . In addition , Hawthorne Abendsen does not appear in the first season of the television version and The Grasshopper Lies Heavy is a series of newsreel films depicting multiple alternative realities rather than a novel ( although this idea may actually be borrowed from Dick 's later novel Valis which features a mysterious film depicting yet another dystopian alternative history of the USA ) . As of the Season 1 finale , these films are being tracked down by SS agents like Blake for dispatch to Hitler for an as - yet - unknown purpose .
  Fact 0.0: The television series introduces several major additional characters.
  Fact 0.1: The narrative details of the television series differ radically from the source novel.
  Fact 0.2: The plotline of the television series differs radically from the source novel.
  Fact 0.3: In the television series, the planned Nazi pre-emptive nuclear strike on Japan, 'Operation Dandelion', is apparently being prevented only by Hitler's personal refusal to authorise it.
  Fact 0.4: Hitler's refusal to authorise Operation Dandelion leads Heydrich and the faction demanding pre-emptive war to plot the Führer's assassination.
  Fact 0.5: Hawthorne Abendsen does not appear in the first season of the television version.
  Fact 0.6: In the television version, The Grasshopper Lies Heavy is a series of newsreel films depicting multiple alternative realities.
  Fact 0.7: In the television version, The Grasshopper Lies Heavy is not a novel.
  Fact 0.8: The idea of The Grasshopper Lies Heavy as newsreel films may actually be borrowed from Dick's later novel Valis.
  Fact 0.9: The novel Valis features a mysterious film depicting yet another dystopian alternative history of the USA.
  Fact 0.10: As of the Season 1 finale, these films are being tracked down by SS agents like Blake.
  Fact 0.11: The films are being tracked down for dispatch to Hitler.
  Fact 0.12: The films are being dispatched to Hitler for an as-yet-unknown purpose.

Retrieved items:
<item 1>
The Man in the High Castle
The pilot episode was released by Amazon Studios on January 15 , 2015 , and was Amazon 's `` most watched pilot ever '' according to Amazon Studios ' vice
president , Roy Price . On February 18 , 2015 , Amazon green - lit the series . The show became available for streaming on November 20 , 2015 . The television
series diverges from the novel in many significant respects . Both the Pacific States of America and the Eastern American puppet state appear to be mere
provinces of the Japanese and German empires without any apparent autonomous ( even quisling ) government institutions whatsoever . The Rocky Mountain States
become an anarchic Neutral Zone . World War II appears to have ended following the destruction of Washington , D.C. with an atomic bomb , rather than a land
invasion as in the book . As for Hitler , while elderly , he is apparently mostly hale in his Season 1 finale appearance , though other characters elsewhere in
the season do reference his supposed physical infirmity .
</item 1>

<item 2>
The Man in the High Castle
The Man in the High Castle won the Hugo Award for Best Novel in 1963 . Beginning in 2015 , the book was adapted as a multi-season TV series , with Dick 's
daughter , Isa Dick Hackett , serving as one of the show 's producers . Reported inspirations include Ward Moore 's alternate Civil War history , Bring the
Jubilee ( 1953 ) , various classic World War II histories , and the I Ching ( referred to in the novel ) . The novel features a `` novel within the novel ''
comprising an alternate history within this alternate history wherein the Allies defeat the Axis ( though in a manner distinct from the actual historical
outcome ) .
</item 2>

<item 3>
The Man in the High Castle
Juliana also has a sister whose murder by the Kenpeitai early in the season instigates her search for the mysterious Man in the High Castle , as well as her
having a mother and stepfather who are significant supporting characters . Joe Cinnadella is renamed Joe Blake and as he becomes closer to Juliana appears to
have growing doubts about his role as a Nazi agent . Robert Childan is , however , a more minor character in Season 1 than the original , while Ed McCarthy has
a rather more prominent and active role . There are several major additional characters introduced by the television series and numerous narrative details and
the plotline differ radically from the source novel . For example , the planned Nazi pre-emptive nuclear strike on Japan , `` Operation Dandelion , '' is
apparently being prevented only by Hitler 's personal refusal to authorise it , leading Heydrich and the faction demanding pre-emptive war to plot the Führer 's
assassination .
</item 3>

<item 4>
The Man in the High Castle
A new paperback edition of the novel was published in 1992 by Vintage Books . Adaptations ( edit ) Audiobook ( edit ) An unabridged The Man in the High Castle
audiobook , read by George Guidall and running approximately 9.5 hours over seven audio cassettes , was released in 1997 . Another unabridged audiobook version
was released in 2008 by Blackstone Audio , read by Tom Wyner and running approximately 8.5 hours over seven CDs . A third unabridged audiobook recording was
released in 2014 by Brilliance Audio , read by Jeff Cummings with a running time of 9 hours 58 minutes . Television ( edit ) Main article : The Man in the High
Castle ( TV series ) After a number of attempts to adapt the book to the screen , in October 2014 Amazon 's film production unit began filming the pilot episode
of The Man in the High Castle in Roslyn , Washington , for release through the Amazon Prime Web video streaming service .
</item 4>

<item 5>
The Man in the High Castle
Retrieved October 25 , 2015 -- via HighBeam Research . Jump up ^ Willis , Jesse ( May 29 , 2003 ) . `` Review of The Man In The High Castle by Philip K. Dick ''
. SFFaudio . Retrieved December 10 , 2015 . Jump up ^ `` The Man in the High Castle '' . BlackstoneAudio.com . Archived from the original on August 9 , 2010 .
Retrieved January 10 , 2016 . Jump up ^ L.B. `` Audiobook review : The Man in the High Castle by Philip K. Dick , read by Tom Weiner '' . audiofilemagazine.com
. Retrieved January 10 , 2016 . Jump up ^ `` The Man in the High Castle '' . Audible , Inc . Jump up ^ Muir , Pat ( October 5 , 2014 ) . `` Roslyn hopes new TV
show brings 15 more minutes of fame '' . Yakima Herald . Retrieved March 28 , 2017 .
</item 5>

<item 6>
The Man in the High Castle
27 -- 52 . External links ( edit ) The Man in the High Castle cover art gallery The Man in the High Castle at the Internet Book List The Man in the High Castle
at Worlds Without End Philip K. Dick ( works ) Novels Gather Yourselves Together ( 1950 ) Voices from the Street ( 1952 ) Solar Lottery ( 1954 ) Mary and the
Giant ( 1954 ) The World Jones Made ( 1954 ) Eye in the Sky ( 1955 ) The Man Who Japed ( 1955 ) A Time for George Stavros ( 1956 ) Pilgrim on the Hill ( 1956 )
The Broken Bubble ( 1956 ) The Cosmic Puppets ( 1957 ) Puttering About in a Small Land ( 1957 ) Nicholas and the Higs ( 1958 ) Time Out of Joint ( 1958 ) In
Milton Lumky Territory ( 1958 ) Confessions of a Crap Artist ( 1959 ) The Man Whose Teeth Were All Exactly Alike ( 1960 ) Humpty Dumpty in Oakland ( 1960 )
Vulcan 's Hammer ( 1960 ) Dr.
</item 6>

<item 7>
The Man in the High Castle
391 -- 5 . Hayles , N. Katherine 1983 . `` Metaphysics and Metafiction in The Man in the High Castle '' , Philip K. Dick . Greenberg , M.H. ; Olander , J.D. (
eds . ) ; New York : Taplinger , 1983 , pp. 53 -- 71 . Malmgren , Carl D. 1980 . `` Philip Dick 's The Man in the High Castle and the Nature of Science
Fictional Worlds '' , Bridges to Science Fiction . Slusser , George E. ; Guffey , George R. ; Rose , Mark ( eds . ) ; Carbondale and Edwardsville : Southern
Illinois University Press , pp. 120 -- 30 . Mountfort , Paul 2016 . `` The I Ching and Philip K. Dick 's The Man in the High Castle '' , Science - Fiction
Studies # 129 , 43 : , pp. 287 -- 309 . Pagetti , Carlo , 2001a .
</item 7>

<item 8>
The Man in the High Castle
Contents ( hide ) 1 Synopsis 1.1 Background 1.2 Plot summary 2 The Grasshopper Lies Heavy 3 Inspirations 4 Reception 5 Adaptations 5.1 Audiobook 5.2 Television
6 Incomplete sequel 7 See also 8 References 9 Further reading 10 External links Synopsis ( edit ) Fictional map of the world after the Axis victory Briefly ,
The Man in the High Castle is a `` fictional picture of a world divided by Germany and Japan , victors of the second World War '' . Background ( edit ) In the
novel 's alternate history , U.S. President Franklin D. Roosevelt was assassinated by Giuseppe Zangara in 1934 leading to the continuation of the Great
Depression and U.S. isolationism during the opening of World War II . Adolf Hitler led Nazi Germany to conquer most of Europe and the Soviet Union , murdering
Jews , Roma , Slavs , and other groups . Meanwhile , Imperial Japan occupied China , before taking control of India and Oceania . The Nazis then helped Italy
conquer most of Africa . As Japan invaded the U.S.
</item 8>

<item 9>
The Man in the High Castle
Frink reveals that the Wyndam - Matson Corporation has been supplying Childan with counterfeit antiques , which effectively works to blackmail Wyndam - Matson
for money to finance Frink 's new jewelry venture . Tagomi and Baynes meet , but Baynes repeatedly delays any real business as they await an expected third
party from Japan . Suddenly , the public receives news of the death of the recently ill Chancellor of Germany , Martin Bormann . Childan tentatively , on
consignment , takes some of Frink 's `` authentic '' new metalwork and attempts to curry favor with a Japanese client , who surprisingly considers Frink 's
jewellery immensely spiritually alive . Juliana and Joe take a road trip to Denver , Colorado , and Joe impulsively decides they should go on a side - trip to
meet the mysterious Hawthorne Abendsen , author of The Grasshopper Lies Heavy , who supposedly lives in a guarded fortress - like estate called the `` High
Castle '' in Cheyenne , Wyoming . Soon , Joseph Goebbels is announced as the new German Chancellor .
</item 9>

<item 10>
The Man in the High Castle
The Verge . Retrieved December 10 , 2015 . Jump up ^ Moylan , Brian . `` Does The Man in the High Castle prove that the best TV is now streamed ? '' . The
Guardian . Retrieved December 10 , 2015 . Jump up ^ `` Hour 25 : A Talk With Philip K. Dick `` Philip K. Dick Fan Site '' . Philipkdickfans.com . June 26 , 1976
. Retrieved December 10 , 2015 . ^ Jump up to : RC , Lord ( 2006 ) . Pink Beam : A Philip K. Dick Companion ( 1st ed . ) . Ward , Colorado : Ganymedean Slime
Mold Pubs . p. 106 . ISBN 9781430324379 . Retrieved December 10 , 2015 . Jump up ^ Dick , Philip K. ( 1995 ) . `` Part 3 . Works Related to ' The Man in the
High Castle ' and its Proposed Sequel '' . In Sutin , Lawrence .
</item 10>

<item 11>
The Man in the High Castle
In the novel , the Italian Empire is a minor power that controls North Africa and the Middle East ; in the series , however , it is shown through maps that
these territories are part of the Nazi Empire , suggesting that either the Italian Empire was annexed after the war or is self - governing within the Reich .
Characters from the book that do appear are in most cases far more fleshed out with deeper and sometimes rather different backstories than their novel originals
. For instance , Wegener is a Standartenführer in the SS , rather than a naval captain ( and oddly there are no German military or naval -- as opposed to SS --
personnel depicted anywhere in the first season ) . Rather than being a member of an organized internal resistance ( and despite his relatively low rank )
Wegener is a close personal confidante of Hitler and his disillusionment with the regime appears to be largely personal . Juliana and Frank are unmarried , but
living together , rather than divorced and separated . Frank has a sister , nephew and niece , although they are killed early in the series , and this propels
him into a more active role in relation to the resistance .
</item 11>

<item 12>
The Man in the High Castle
Childan 's store is stocked in part with antiques from the Wyndam - Matson Corporation , a metalworking company . Frank Frink ( formerly Fink ) , a secretly
Jewish -- American veteran of World War II , has just been fired from the Wyndam - Matson factory , when he agrees to join a former coworker to begin a
handcrafted jewelry business . Meanwhile , Frink 's ex-wife , Juliana , works as a judo instructor in Cañon City , Colorado ( in the neutral buffer zone of
Mountain States ) , where she begins a sexual relationship with an Italian truck driver and ex-soldier , Joe Cinnadella . Throughout the book , many of these
characters frequently make important decisions using prophetic messages they interpret from the I Ching . Many characters are also reading a widely banned yet
extremely popular new novel , The Grasshopper Lies Heavy , which depicts an alternate history in which the Allies won World War II , a concept that amazes and
intrigues its readers .
</item 12>

<item 13>
The Man in the High Castle
Soon , Joseph Goebbels is announced as the new German Chancellor . Baynes and Tagomi finally meet their Japanese contact as two agents of the Nazi secret police
, the Sicherheitsdienst ( SD ) , close in to arrest Baynes , who is actually revealed to be a Nazi defector named Rudolf Wegener . Wegener warns his contact , a
famed Japanese general , of Operation Dandelion , an upcoming Goebbels - approved plan for the Nazis to surprise - attack the Japanese Home Islands , in order
to obliterate them in one swift stroke . As Frink is elsewhere exposed as a Jew and arrested , Wegener and Tagomi are confronted by the SD agents , both of whom
Tagomi shoots dead with an antique American pistol . Back in Colorado , Joe abruptly changes his appearance and mannerisms before the trip to the High Castle ,
leading Juliana to deduce that he intends to actually murder Abendsen . Joe confirms this , revealing himself to be an undercover Swiss Nazi assassin . Juliana
mortally wounds Joe and drives off to warn Abendsen of the threat to his life .
</item 13>

<item 14>
The Man in the High Castle
The Nazis have drained the Mediterranean to make room for farmland , developed and used the hydrogen bomb , and designed rockets for extremely fast travel
across the world as well as space , having colonized the Moon , Venus , and Mars . The novel is set mostly in San Francisco in the P.S.A. ; here , Chinese
residents first appear in the novel as second - class citizens and black people as slaves . The secondary setting of the novel is the Rocky Mountains States ,
namely the cities of Cañon City , Denver and Cheyenne . Plot summary ( edit ) In 1962 , fifteen years after Imperial Japan and Nazi Germany have won World War
II , Robert `` Bob '' Childan owns an Americana antique shop in San Francisco , California ( located in the Japanese - occupied Pacific States of America ) ,
which is most commonly frequented by the Japanese , who make a fetish of romanticized American cultural artifacts . Childan is contacted by Nobusuke Tagomi , a
high - ranking Japanese trade official , who is seeking a gift to impress a visiting Swedish industrialist named Baynes .
</item 14>

<item 15>
The Man in the High Castle
Wegener flies back to Germany where upon landing learns that Reinhard Heydrich ( a member of the anti-Dandelion faction ) has launched a coup against Goebbels ,
possibly installing himself as Chancellor . Meanwhile , Tagomi remains shaken by the shootout and goes to Childan to sell back the gun he used in the fight ;
however , instead , sensing the energy from one of Frink 's jewelery items , Tagomi impulsively buys it from Childan , before undergoing a spiritually intense
ambiguous moment where he momentarily perceives an alternative - history version of San Francisco . Later , Tagomi on a whim forces the German authorities to
release Frink , whom Tagomi has never met and does not know is the maker of the jewelery . Juliana soon has her own spiritual experience when she arrives in
Cheyenne . There , she discovers that Abendsen now lives in a normal house with his family , having left behind the High Castle due to a change of outlook ; he
no longer preoccupies himself with thoughts that he might soon be assassinated .
</item 15>

<item 16>
The Man in the High Castle
In contrast , Nazi Germany is shown as controlling all of Europe , Africa and the Middle East . The German Empire also controls all of the United States and
Canada up to the Rockies in the west and South American countries like Brazil . Germany also controls the western parts of former USSR such as the Ukraine .
There are also buffer zones between the empires . Neither empire seems to have invaded Mexico and this neutral zone continues up through the Rockies and through
Canada . A similar neutral zone is seen dividing Russia in half . Season two also shows two very different lifestyles in the Japanese controlled Pacific states
and the German controlled east . The Germans have colonized the eastern states and are assimilating its inhabitants into Nazi beliefs . The Japanese Empire is
occupying the pacific states versus colonizing them . There is enforced segregation between Japanese and Americans citizens . It is implied that Native
Americans and Pacific Islanders were exterminated by the Germans . Incomplete sequel ( edit ) In a 1976 interview , Dick said he planned to write a sequel novel
to The Man in the High Castle : `` And so there 's no real ending on it . I like to regard it as an open ending .
</item 16>

<item 17>
The Man in the High Castle
, a non-profit organization . About Wikipedia
</item 17>

<item 18>
The Man in the High Castle
In addition , Hawthorne Abendsen does not appear in the first season of the television version and The Grasshopper Lies Heavy is a series of newsreel films
depicting multiple alternative realities rather than a novel ( although this idea may actually be borrowed from Dick 's later novel Valis which features a
mysterious film depicting yet another dystopian alternative history of the USA ) . As of the Season 1 finale , these films are being tracked down by SS agents
like Blake for dispatch to Hitler for an as - yet - unknown purpose . In season two we see a map on John Smith 's wall of the world . From this map we can see
that Japan controls the entirety of the Pacific Ocean and most of the Asian continent , including China , India and half of Russia . Japan is also shown to
control Australia , New Zealand , western Canada , Alaska and , all pacific states in the USA . We also see that that the Japanese Empire controls the Yucatán
Peninsula and South American countries like Chile . In contrast , Nazi Germany is shown as controlling all of Europe , Africa and the Middle East .
</item 18>

<item 19>
The Man in the High Castle
The Man in the High Castle - wikipedia The Man in the High Castle Jump to : navigation , search This article is about the novel . For the 2015 TV adaptation ,
see The Man in the High Castle ( TV series ) . The Man in the High Castle Cover of first edition ( hardcover ) Author Philip K. Dick Country United States
Language English Genre Alternate history Publisher Putnam Publication date October 1962 Media type Print ( Hardcover & Paperback ) Pages 240 OCLC 145507009
Dewey Decimal 813.54 The Man in the High Castle ( 1962 ) is an alternate history novel by American writer Philip K. Dick . Set in 1962 , fifteen years after an
alternative ending to World War II , the novel concerns intrigues between the victorious Axis Powers -- primarily , Imperial Japan and Nazi Germany -- as they
rule over the former United States , as well as daily life under the resulting totalitarian rule . The Man in the High Castle won the Hugo Award for Best Novel
in 1963 .
</item 19>

<item 20>
The Man in the High Castle
Yakima Herald . Retrieved March 28 , 2017 . Jump up ^ Andreeva , Nellie ( July 24 , 2014 ) . `` Amazon Studios Adds Drama ' The Man In The High Castle ' ,
Comedy ' Just Add Magic ' To Pilot Slate '' . Deadline . Retrieved January 10 , 2016 . Jump up ^ `` The Man in the High Castle : Season 1 , Episode 1 '' .
Amazon.com . Retrieved January 17 , 2015 . Jump up ^ `` The Man in the High Castle '' . Internet Movie Database . Retrieved January 18 , 2015 . Jump up ^ Lewis
, Hilary ( February 18 , 2015 ) . `` Amazon Orders 5 New Series Including ' Man in the High Castle ' '' . The Hollywood Reporter . Retrieved December 10 , 2015
. Jump up ^ Robertson , Adi ( February 18 , 2015 ) . `` Amazon green - lights The Man in the High Castle TV series '' . The Verge . Retrieved December 10 , 2015
.
</item 20>
=== END ITEM id=daf9423725b2cb69 ===
