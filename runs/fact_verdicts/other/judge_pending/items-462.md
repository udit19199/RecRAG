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

=== ITEM id=34f281f161a64c43 ===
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
The wide availability of drawing instruments makes drawing one of the most common artistic activities . In addition to its more artistic forms , drawing is
frequently used in commercial illustration , animation , architecture , engineering and technical drawing . A quick , freehand drawing , usually not intended as
a finished work , is sometimes called a sketch . An artist who practices or works in technical drawing may be called a drafter , draftsman or a draughtsman .
Contents ( hide ) 1 Overview 2 History 2.1 Drawing in communication 2.2 Drawing in manuscripts 2.3 Drawing in science 2.4 Drawing as artistic expression 3
Notable artists and draftsmen 4 Materials 5 Technique 6 Tone 7 Form and proportion 8 Perspective 9 Artistry 10 Process 11 Seven Ps of drawing 12 See also 13
References 14 External links Overview ( edit ) Galileo Galilei . Phases of the Moon . 1616 . Drawing is one of the major forms of expression within the visual
arts . It is generally concerned with the marking of lines and areas of tone onto paper / other material , where the accurate representation of the visual world
is expressed upon a plane surface .
</item 1>

<item 2>
Drawing
Sometimes the artist leaves a section of the image untouched while filling in the remainder . The shape of the area to preserve can be painted with masking
fluid or cut out of a frisket and applied to the drawing surface , protecting the surface from stray marks until the mask is removed . Another method to
preserve a section of the image is to apply a spray - on fixative to the surface . This holds loose material more firmly to the sheet and prevents it from
smearing . However the fixative spray typically uses chemicals that can harm the respiratory system , so it should be employed in a well - ventilated area such
as outdoors . Another technique is subtractive drawing in which the drawing surface is covered with graphite or charcoal and then erased to make the image .
Tone ( edit ) A pencil drawing with hatching and shading Shading is the technique of varying the tonal values on the paper to represent the shade of the
material as well as the placement of the shadows . Careful attention to reflected light , shadows and highlights can result in a very realistic rendition of the
image . Blending uses an implement to soften or spread the original drawing strokes .
</item 2>

<item 3>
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
</item 3>

<item 4>
Drawing
At this point , drawing was commonly used as a tool for thought and investigation , acting as a study medium whilst artists were preparing for their final
pieces of work . The Renaissance brought about a great sophistication in drawing techniques , enabling artists to represent things more realistically than
before , and revealing an interest in geometry and philosophy . The invention of the first widely available form of photography led to a shift in the hierarchy
of the arts . Photography offered an alternative to drawing as a method for accurately representing visual phenomena , and traditional drawing practice was
given less emphasis as an essential skill for artists , particularly so in Western society . Example of a typical drawing by American artist and notable
draftsman , Jean - Michel Basquiat , Untitled ( Axe / Rene ) 1982 . Basquiat produced over 1500 drawings and pushed the boundaries of drawing in the late 20th -
century Notable artists and draftsmen ( edit ) Drawing became significant as an art form around the late 15th century , with artists and master engravers such
as Albrecht Dürer and Martin Schongauer ( c. 1448 - 1491 ) , the very first Northern engraver known by name .
</item 4>

<item 5>
Drawing
Jump up ^ Ruskin , John ( 1857 ) . The Elements of Drawing . Mineola , NY : Dover Publishcations Inc . Jump up ^ McManus , I.C. ; Chamberlain , R.S. ; Loo , P.
- K. ; Rankin , Q. ; Riley , H. ; Brunswick , N. ( 2010 ) . `` Art students who can not draw : exploring the relations between drawing ability , visual memory ,
accuracy of copying , and dyslexia '' ( PDF ) . Psychology of Aesthetics , Creativity and the Arts . 4 : 18 -- 30 . doi : 10.1037 / a0017335 . Jump up ^ Fayena
- Tawil , F. ; Kozbelt , A. ; Sitaras , S. ( 2011 ) . `` Think global , act local : A protocol analysis comparison of artists ' and nonartists ' cognitions ,
metacognitions , and evaluations while drawing '' . Psychology of Aesthetics , Creativity and the Arts . 5 : 135 -- 45 .
</item 5>

<item 6>
Drawing
Traditional drawings were monochrome , or at least had little colour , while modern colored - pencil drawings may approach or cross a boundary between drawing
and painting . In Western terminology , drawing is distinct from painting , even though similar media often are employed in both tasks . Dry media , normally
associated with drawing , such as chalk , may be used in pastel paintings . Drawing may be done with a liquid medium , applied with brushes or pens . Similar
supports likewise can serve both : painting generally involves the application of liquid paint onto prepared canvas or panels , but sometimes an underdrawing is
drawn first on that same support . Drawing is often exploratory , with considerable emphasis on observation , problem - solving and composition . Drawing is
also regularly used in preparation for a painting , further obfuscating their distinction . Drawings created for these purposes are called studies Madame
Palmyre with Her Dog , 1897 . Henri de Toulouse - Lautrec There are several categories of drawing , including figure drawing , cartooning , doodling , and free
hand .
</item 6>

<item 7>
Drawing
Drawing - wikipedia Drawing Jump to : navigation , search For other uses , see Drawing ( disambiguation ) . Pen and wash lion by Rembrandt in the Louvre Drawing
is a form of visual art in which a person uses various drawing instruments to mark paper or another two - dimensional medium . Instruments include graphite
pencils , pen and ink , inked brushes , wax colored pencils , crayons , charcoal , chalk , pastels , various kinds of erasers , markers , styluses , various
metals ( such as silverpoint ) and electronic drawing . A drawing instrument releases a small amount of material onto a surface , leaving a visible mark . The
most common support for drawing is paper , although other materials , such as cardboard , plastic , leather , canvas , and board , may be used . Temporary
drawings may be made on a blackboard or whiteboard or indeed almost anything . The medium has been a popular and fundamental means of public expression
throughout human history . It is one of the simplest and most efficient means of communicating visual ideas . The wide availability of drawing instruments makes
drawing one of the most common artistic activities .
</item 7>

<item 8>
Drawing
Escher Arshile Gorky George Grosz Paul Klee Oscar Kokoschka Käthe Kollwitz Alfred Kubin André Masson Alphonse Mucha Jules Pascin Pablo Picasso Egon Schiele Jean
- Michel Basquiat Andy Warhol Frank Auerbach 21st : Tracey Emin Banksy Materials ( edit ) The medium is the means by which ink , pigment or color are delivered
onto the drawing surface . Most drawing media are either dry ( e.g. graphite , charcoal , pastels , Conté , silverpoint ) , or use a fluid solvent or carrier (
marker , pen and ink ) . Watercolor pencils can be used dry like ordinary pencils , then moistened with a wet brush to get various painterly effects . Very
rarely , artists have drawn with ( usually decoded ) invisible ink . Metalpoint drawing usually employs either of two metals : silver or lead . More rarely used
are gold , platinum , copper , brass , bronze , and tinpoint . Paper comes in a variety of different sizes and qualities , ranging from newspaper grade up to
high quality and relatively expensive paper sold as individual sheets .
</item 8>

<item 9>
Drawing
Pen and ink drawings often use hatching -- groups of parallel lines . Cross-hatching uses hatching in two or more different directions to create a darker tone .
Broken hatching , or lines with intermittent breaks , form lighter tones -- and controlling the density of the breaks achieves a gradation of tone . Stippling
uses dots to produce tone , texture and shade . Different textures can be achieved depending on the method used to build tone . Drawings in dry media often use
similar techniques , though pencils and drawing sticks can achieve continuous variations in tone . Typically a drawing is filled in based on which hand the
artist favors . A right - handed artist draws from left to right to avoid smearing the image . Erasers can remove unwanted lines , lighten tones , and clean up
stray marks . In a sketch or outline drawing , lines drawn often follow the contour of the subject , creating depth by looking like shadows cast from a light in
the artist 's position . Sometimes the artist leaves a section of the image untouched while filling in the remainder .
</item 9>

<item 10>
Drawing
There are also many drawing methods , such as line drawing , stippling , shading , the surrealist method of entopic graphomania ( in which dots are made at the
sites of impurities in a blank sheet of paper , and lines are then made between the dots ) , and tracing ( drawing on a translucent paper , such as tracing
paper , around the outline of preexisting shapes that show through the paper ) . A quick , unrefined drawing may be called a sketch . In fields outside art ,
technical drawings or plans of buildings , machinery , circuitry and other things are often called `` drawings '' even when they have been transferred to
another medium by printing . History ( edit ) Drawing in communication ( edit ) Drawing is one of the oldest forms of human expression , with evidence for its
existence preceding that of written communication . It is believed that drawing was used as a specialised form of communication before the invention of the
written language , demonstrated by the production of cave and rock paintings around 30,000 years ago ( Art of the Upper Paleolithic ) . These drawings , known
as pictograms , depicted objects and abstract concepts .
</item 10>
=== END ITEM id=34f281f161a64c43 ===

=== ITEM id=cc1020022a125d24 ===
Gold sentences and facts:
Sentence 0: Albany International Airport (IATA: ALB, ICAO: KALB, FAA LID: ALB) is a public airport seven miles (11 km) northwest of Albany, in Albany County, New York, United States.
  Fact 0.0: Albany International Airport has the IATA code ALB.
  Fact 0.1: Albany International Airport has the ICAO code KALB.
  Fact 0.2: Albany International Airport has the FAA LID ALB.
  Fact 0.3: Albany International Airport is a public airport.
  Fact 0.4: Albany International Airport is seven miles (11 km) northwest of Albany.
  Fact 0.5: Albany International Airport is in Albany County, New York, United States.
Sentence 1: Dane County Regional Airport (DCRA) (IATA: MSN, ICAO: KMSN, FAA LID: MSN) (Truax Field) is a civil-military airport located six miles northeast of downtown Madison, the capital of Wisconsin.
  Fact 1.0: Dane County Regional Airport (DCRA) has the IATA code MSN.
  Fact 1.1: Dane County Regional Airport (DCRA) has the ICAO code KMSN.
  Fact 1.2: Dane County Regional Airport (DCRA) has the FAA LID MSN.
  Fact 1.3: Dane County Regional Airport is also known as Truax Field.
  Fact 1.4: Dane County Regional Airport is a civil-military airport.
  Fact 1.5: Dane County Regional Airport is located six miles northeast of downtown Madison.
  Fact 1.6: Madison is the capital of Wisconsin.

Retrieved items:
<item 1>
Grand Forks Municipal Airport
Grand Forks Municipal Airport is a former airport, located within current city limits approximately 3 mi west-northwest of central Grand Forks, North Dakota.

 It was closed shortly after World War II and is now redeveloped as part of the urban area of Grand Forks.
</item 1>

<item 2>
Raleigh Executive Jetport
Raleigh Exec: The Raleigh Executive Jetport @ Sanford-Lee County or Raleigh Exec Jetport at Sanford-Lee CountyFAA Airport Master Record for TTA (Form 5010 )
(ICAO: KTTA, FAA LID: TTA) is a public use airport located seven nautical miles (8 mi, 13 km) northeast of the central business district of Sanford, a city in
Lee County, North Carolina, United States.

 It is owned by the Sanford-Lee County Regional Airport Authority and was previously known as Sanford-Lee County Regional Airport.

 This airport is included in the National Plan of Integrated Airport Systems for 2011–2015, which categorized it as a "reliever airport" for Raleigh-Durham
International Airport.
</item 2>

<item 3>
Brainerd Lakes Regional Airport is a city- and county-owned, general-aviation airport near Brainerd, Minnesota, with one commercial airline. Grand Sky,
established in 2015 at Grand Forks Air Force Base, is a 217-acre UAS business park with runway access. Grand Forks Municipal Airport closed after World War II
and became urban land; Grand Forks International Airport serves the area and offers customs but no scheduled international flights. Nearby Emerado had 414
residents in
</item 3>

<item 4>
Truax Field Air National Guard Base
Truax Field Air National Guard Base (IATA: MSN, ICAO: KMSN, FAA LID: MSN) , also known as Truax Field, is a military facility located at Dane County Regional
Airport.

 It is located five miles (8 km) northeast of the center of Madison, a city in Dane County, Wisconsin, United States.
</item 4>

<item 5>
Eagle County Regional Airport
Eagle County Regional Airport (IATA: EGE, ICAO: KEGE, FAA LID: EGE) (Vail/Eagle Airport or the Eagle Vail Airport) is four miles (6 km) west of Eagle, Colorado.

 The airport serves its namesake Eagle County, which includes visitors to the nearby Vail and Beaver Creek ski resorts.

 It covers 632 acre and has one runway.

 The History Channel rated Eagle County Regional Airport as #8 on its list of Most Extreme Airports in July, 2010 due to the elevation, weather variability, an
approach through mountainous terrain and challenging departure procedures.

 In 2008–2009, the Airport completed a runway repaving and extension project, increasing the runway length to 9,000 feet.
</item 5>

<item 6>
Air Wisconsin
Air Wisconsin Airlines is a regional airline based at Appleton International Airport in the town of Greenville, Wisconsin, United States, near Appleton.

 Air Wisconsin is the largest privately held regional airline in the United States.

 It currently operates regional jet flights as American Eagle under contract to American Airlines via a code sharing agreement, serving cities in the U.S. and
Canada with hubs at Boston Logan International Airport (BOS), Charlotte Douglas International Airport (CLT), Philadelphia International Airport (PHL) and Ronald
Reagan Washington National Airport (DCA) .

 Air Wisconsin previously operated United Express service on behalf of United Airlines followed by US Airways Express service on behalf of US Airways prior to
becoming an American Eagle regional air carrier.

 The company has announced it will once again partner with United Airlines as a United Express code sharing air carrier with primary hubs to be located at
Chicago O'Hare International Airport (ORD) and Washington Dulles International Airport (IAD) beginning in September 2017 and will be "exclusively operating" as
United Express by March 2018.
</item 6>

<item 7>
Susquehanna Area Regional Airport Authority
The Susquehanna Area Regional Airport Authority (SARAA) is the governing authority of Harrisburg International Airport, Capital City Airport, Franklin County
Regional Airport and Gettysburg Regional Airport in south-central Pennsylvania.

 SARAA was incorporated on September 9, 1997, and officially took over control of HIA and CXY airports from the Commonwealth of Pennsylvania on January 1, 1998.
</item 7>

<item 8>
Yakutat Airport
Yakutat Airport (IATA: YAK, ICAO: PAYA, FAA LID: YAK) is a state owned, public use airport located three nautical miles (6 km) southeast of the central business
district of Yakutat, a city and borough in the U.S. state of Alaska which has no road access to the outside world.

 Airline service is subsidized by the Essential Air Service program.
</item 8>

<item 9>
Wilmington International Airport
Wilmington International Airport (IATA: ILM, ICAO: KILM, FAA LID: ILM) is a public airport located just north of Wilmington, North Carolina, in unincorporated
Wrightsboro, Cape Fear Township, New Hanover County.
</item 9>

<item 10>
Grand Forks International Airport
Grand Forks International Airport (IATA: GFK, ICAO: KGFK, FAA LID: GFK) is a public airport five miles (8 km) northwest of Grand Forks, in Grand Forks County,
North Dakota.

 GFK has no scheduled passenger flights out of the country but has an "international" title (like many other airports) because it has customs service for
arrivals from Canada and other countries.
</item 10>

<item 11>
The entries describe U.S. and Saudi airports and authorities: Atlanta South (formerly Tara Field); remote Yakutat, served through Essential Air Service;
Wilmington, NC; Pennsylvania’s SARAA, overseeing four airports; Ta’if, a regional airport with international flights; Raleigh Exec, a reliever; Texarkana,
serving general aviation and American Eagle; Pensacola, despite its name, without direct international flights; Wilmington, Delaware; Columbus (formerly Port
Columbus); Amarillo, renamed for
</item 11>

<item 12>
Albany International Airport
Albany International Airport (IATA: ALB, ICAO: KALB, FAA LID: ALB) is a public airport seven miles (11 km) northwest of Albany, in Albany County, New York,
United States.

 It is owned by the Albany County Airport Authority.
</item 12>

<item 13>
Jekyll Island Airport
Jekyll Island Airport is a small general aviation airport located in Jekyll Island, GA.

 It is around 2 miles away from central Jekyll Island, GA.

 Due to its small runway size and the nearby Brunswick Golden Isles Airport, no commercial airlines fly there, but scenic tours of the island fly from there.

 The airport has 3 based aircraft, and around 74 aircraft operations a day.
</item 13>

<item 14>
Dane County Regional Airport
Dane County Regional Airport (DCRA) (IATA: MSN, ICAO: KMSN, FAA LID: MSN) (Truax Field) is a civil-military airport located six miles northeast of downtown
Madison, the capital of Wisconsin.

 In the Federal Aviation Administration (FAA) National Plan of Integrated Airport Systems for 2017–2021, it is categorized as a small-hub primary commercial
service facility.
</item 14>

<item 15>
Lafayette Regional Airport
Lafayette Regional Airport (IATA: LFT, ICAO: KLFT, FAA LID: LFT) is a public airport two miles (4 km) southeast of Lafayette, in Lafayette Parish, Louisiana,
United States.

 It is independently owned and operated.
</item 15>

<item 16>
Lea County Regional Airport
Lea County Regional Airport (IATA: HOB, ICAO: KHOB) (Lea County-Hobbs Airport) is four miles (6.4 km) west of Hobbs, in Lea County, New Mexico.

 The airport covers 898 acre and has three runways.

 It is an FAA certified commercial airport served by United Airlines' affiliate with daily regional flights.

 Lea County Regional Airport is the largest of the three airports owned and operated by Lea County Government.

 Lea County also owns and operated two general aviation airports in Lovington and Jal, New Mexico.
</item 16>

<item 17>
Brainerd Lakes Regional Airport
Brainerd Lakes Regional Airport (IATA: BRD, ICAO: KBRD, FAA LID: BRD) is a public use airport located three nautical miles (6 km) northeast of the central
business district of Brainerd, a city in Crow Wing County, Minnesota, United States.

 The airport is owned by the city and county.

 It is mostly used for general aviation but is also served by one commercial airline.
</item 17>

<item 18>
Wilmington Airport (Delaware)
Wilmington Airport (IATA: ILG) (also known as Wilmington/Philadelphia Regional Airport, New Castle County Airport, or New Castle Airport) is an airport located
in unincorporated New Castle County, Delaware near Wilmington, Delaware.

 Owned by the Delaware River and Bay Authority, it is five miles (8 km) south of Wilmington and about 30 miles (50 km) from Philadelphia.

 It is included in the Federal Aviation Administration (FAA) National Plan of Integrated Airport Systems for 2017–2021, in which it is categorized as a non-hub
primary commercial service facility.
</item 18>

<item 19>
Pago Pago International Airport
Pago Pago International Airport (IATA: PPG, ICAO: NSTU, FAA LID: PPG) , also known as Tafuna Airport, is a public airport located 7 miles (11.3 km) southwest of
the central business district of Pago Pago, in the village and plains of Tafuna on the island of Tutuila in American Samoa, an unincorporated territory of the
United States.
</item 19>

<item 20>
Salt Lake City International Airport
Salt Lake City International Airport (IATA: SLC, ICAO: KSLC, FAA LID: SLC) is a civil-military airport located about 4 miles west of Downtown Salt Lake City,
Utah in the United States.

 The airport is the closest commercial airport for more than 2.5 million people and is within a 30-minute drive of nearly 1.3 million jobs.
</item 20>
=== END ITEM id=cc1020022a125d24 ===

=== ITEM id=89e6cc6fbbeabe7c ===
Gold sentences and facts:
Sentence 0: The Day the Music Died The memorial marking the crash site , 2003 Accident summary Date February 3 , 1959 ( 1959 - 02 - 03 ) Summary Spatial disorientation , loss of control in near - IMC conditions Site Near Clear Lake , Iowa , United States 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿ / ﻿ 43.220361 ° N 93.381417 ° W ﻿ / 43.220361 ; - 93.381417 Coordinates : 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿ / ﻿ 43.220361 ° N 93.381417 ° W ﻿ / 43.220361 ; - 93.381417 Passengers Crew Fatalities 4 ( all ) Survivors 0 Aircraft type Beechcraft Bonanza Operator Dwyer Flying Service , Mason City , Iowa Registration N3794N Flight origin Mason City Municipal Airport , Iowa Destination Hector Airport , North Dakota
  Fact 0.0: The Day the Music Died has a memorial marking the crash site, photographed in 2003.
  Fact 0.1: The accident date was February 3, 1959 (1959-02-03).
  Fact 0.2: The accident summary is spatial disorientation and loss of control in near-IMC conditions.
  Fact 0.3: The accident site is near Clear Lake, Iowa, United States.
  Fact 0.4: The accident site coordinates are 43°13′13.3″N 93°22′53.1″W.
  Fact 0.5: The accident site coordinates are 43.220361°N 93.381417°W.
  Fact 0.6: The accident had 4 fatalities, all of the people involved.
  Fact 0.7: The accident had 0 survivors.
  Fact 0.8: The aircraft type was a Beechcraft Bonanza.
  Fact 0.9: The operator was Dwyer Flying Service, of Mason City, Iowa.
  Fact 0.10: The aircraft registration was N3794N.
  Fact 0.11: The flight origin was Mason City Municipal Airport, Iowa.
  Fact 0.12: The flight destination was Hector Airport, North Dakota.
Sentence 1: At the time , Holly and his band , consisting of Waylon Jennings , Tommy Allsup , and Carl Bunch , were playing on the `` Winter Dance Party '' tour across the United States Midwest . Rising artists Valens and Richardson had joined the tour , as well . The long journeys between venues on board the cold , uncomfortable tour buses adversely affected the performers , with cases of flu and even frostbite . After stopping at Clear Lake to perform , and frustrated by such conditions , Holly chose to charter a plane to reach their next venue in Moorhead , Minnesota . Richardson , who had the flu , swapped places with Jennings , taking his seat on the plane , while Allsup lost his seat to Valens on a coin toss . Soon after takeoff , late at night and in poor , wintry weather conditions , the pilot lost control of the light aircraft , a Beechcraft Bonanza , which subsequently crashed into a cornfield . Everyone on board was killed . The event has since been mentioned in various songs and films . A number of monuments have been erected at the crash site and in Clear Lake , where an annual memorial concert is also held at the Surf Ballroom , the venue that hosted the artists ' last performance .
  Fact 1.0: At the time, Holly and his band were playing on the 'Winter Dance Party' tour across the United States Midwest.
  Fact 1.1: Holly's band consisted of Waylon Jennings, Tommy Allsup, and Carl Bunch.
  Fact 1.2: Rising artists Valens and Richardson had joined the tour.
  Fact 1.3: The long journeys between venues on board the cold, uncomfortable tour buses adversely affected the performers.
  Fact 1.4: The performers had cases of flu.
  Fact 1.5: The performers had cases of frostbite.
  Fact 1.6: After stopping at Clear Lake to perform, and frustrated by such conditions, Holly chose to charter a plane.
  Fact 1.7: Holly chartered the plane to reach the next venue in Moorhead, Minnesota.
  Fact 1.8: Richardson, who had the flu, swapped places with Jennings, taking Jennings's seat on the plane.
  Fact 1.9: Allsup lost his seat to Valens on a coin toss.
  Fact 1.10: Soon after takeoff, late at night and in poor, wintry weather conditions, the pilot lost control of the light aircraft.
  Fact 1.11: The light aircraft was a Beechcraft Bonanza.
  Fact 1.12: The aircraft subsequently crashed into a cornfield.
  Fact 1.13: Everyone on board was killed.
  Fact 1.14: The event has since been mentioned in various songs and films.
  Fact 1.15: A number of monuments have been erected at the crash site.
  Fact 1.16: A number of monuments have been erected in Clear Lake.
  Fact 1.17: An annual memorial concert is also held at the Surf Ballroom.
  Fact 1.18: The Surf Ballroom was the venue that hosted the artists' last performance.

Retrieved items:
<item 1>
On February 3, 1959, a Beechcraft Bonanza operated by Dwyer Flying Service crashed near Clear Lake, Iowa, killing pilot Roger Peterson and passengers Buddy
Holly, Ritchie Valens, and the Big Bopper. The flight had been chartered to take the musicians to Fargo after a concert. Investigators attributed the crash to
spatial disorientation and loss of control in near-instrument conditions. The aircraft was not named “American Pie.”
</item 1>

<item 2>
The Day the Music Died
The Day the Music Died - wikipedia The Day the Music Died Jump to : navigation , search This article is about the plane crash . For other uses , see The Day the
Music Died ( disambiguation ) . The Day the Music Died The memorial marking the crash site , 2003 Accident summary Date February 3 , 1959 ( 1959 - 02 - 03 )
Summary Spatial disorientation , loss of control in near - IMC conditions Site Near Clear Lake , Iowa , United States 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿
/ ﻿ 43.220361 ° N 93.381417 ° W ﻿ / 43.220361 ; - 93.381417 Coordinates : 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿ / ﻿ 43.220361 ° N 93.381417 ° W ﻿ /
43.220361 ; - 93.381417 Passengers Crew Fatalities 4 ( all ) Survivors 0 Aircraft type Beechcraft Bonanza Operator Dwyer Flying Service ,
</item 2>

<item 3>
The Day the Music Died
Don McLean later addressed the accident in his song `` American Pie '' ( 1971 ) , dubbing it `` the Day the Music Died '' , which for McLean symbolized the ``
loss of innocence '' of the early rock - and - roll generation . See also ( edit ) Aviation portal Iowa portal Rock and Roll portal Patsy Cline plane crash
Stevie Ray Vaughan helicopter crash Bill Graham helicopter crash Randy Rhoads plane crash 1969 Newton Cessna 172 crash Lynyrd Skynyrd plane crash References (
edit ) ^ Jump up to : Suddath , Claire ( February 3 , 2009 ) . `` The Day the Music Died '' . Time . Retrieved April 29 , 2015 . Jump up ^ Everitt 2004 , p. 10
. ^ Jump up to : http://www.startribune.com/buddy-holly-the-tour-from-hell/38282249/ ^ Jump up to : Everitt 2004 , p. 13 . Jump up ^ `` Connection to Buddy
Holly Death '' . WeGoNews.com . Retrieved February 3 , 2011 .
</item 3>

<item 4>
The Day the Music Died
.. His Greatest Hits Volume 2 History of Ritchie Valens The Best of Ritchie Valens Songs `` Donna '' `` Bony Moronie '' `` La Bamba '' `` Bluebirds over the
Mountain '' `` We Belong Together '' Related Del - Fi Records Chicano rock Bob Keane The Day the Music Died ( 1959 plane crash ) La Bamba ( film ) ← 1958
Aviation accidents and incidents in 1959 ( 1959 ) 1960 → Jan 8 Southeast Airlines Flight 308 Jan 11 Lufthansa Flight 502 Feb 3 American Airlines Flight 320 Feb
3 Clear Lake crash ( `` The Day the Music Died '' ) Feb 17 Turkish Airlines Gatwick crash Apr 23 Air Charter Turkey crash May 12 Capital Airlines Flight 75 Jun
26 TWA Flight 891 Jun 30 Okinawa F - 100 crash Aug 15 American Airlines Flight 514 Aug 19 Transair Douglas Dakota accident Sep 24 TAI Flight 307 Sep 29 Braniff
Flight 542 Oct 30 Piedmont Airlines Flight 349 Nov 16 National Airlines Flight 967 Nov 21 Ariana Afghan Airlines Flight 202 Retrieved from `` https://en.
</item 4>

<item 5>
The Day the Music Died
Furthermore , Peterson , who had failed an instrument checkride nine months before the accident , had received his instrument training on airplanes equipped
with a conventional artificial horizon as source of aircraft attitude information , while N3794N was equipped with an older - type Sperry F3 attitude gyroscope
. Crucially , the two types of instruments display the same aircraft pitch attitude information in graphically opposite ways . The CAB concluded that the
accident was due to `` the pilot 's unwise decision to embark on a flight '' that required instrument flying skills he had not proved to have . A contributing
factor was the pilot 's unfamiliarity with the old - style attitude gyroscope fitted on board the aircraft , which may have caused him to believe that he was
climbing when he was in fact descending ( an example of spatial disorientation ) . Another contributing factor was the `` seriously inadequate '' weather
briefing provided to the pilot , which `` failed to even mention adverse flying condition which should have been highlighted '' . Subsequent investigations (
edit ) On March 6 , 2007 , in Beaumont , Texas , Richardson 's body was exhumed for reburial in a more fitting part of the local Forest Lawn cemetery .
</item 5>

<item 6>
On February 3, the plane carrying Buddy Holly, Ritchie Valens, and J.P. “The Big Bopper” Richardson took off from Mason City, Iowa, in worsening weather. Pilot
Roger Peterson lost radio contact; the wreckage was found hours later, less than six miles from the airport. The Civil Aeronautics Board concluded he undertook
a flight beyond his instrument qualifications, likely became spatially disoriented by an unfamiliar gyroscope, and received a seriously inadequate weather
briefing. The
</item 6>

<item 7>
No record indicates that plane N3794N had a name. The accepted account says flu-stricken J.P. “The Big Bopper” Richardson took Waylon Jennings’s seat; Holly
joked about Jennings’s bus freezing, and Jennings replied that he hoped Holly’s plane crashed. Ritchie Valens won a coin toss against Tommy Allsup for a seat.
Dion later disputed this account, saying Holly offered seats to him, Valens, and Richardson; Valens was ill, and Dion won the
</item 7>

<item 8>
The Day the Music Died
Mason City , Iowa Registration N3794N Flight origin Mason City Municipal Airport , Iowa Destination Hector Airport , North Dakota On February 3 , 1959 , rock
and roll musicians Buddy Holly , Ritchie Valens , and J.P. `` The Big Bopper '' Richardson were killed in a plane crash near Clear Lake , Iowa , together with
pilot Roger Peterson . The event later became known as `` The Day the Music Died '' , after singer - songwriter Don McLean referred to it as such in his 1971
song `` American Pie '' . At the time , Holly and his band , consisting of Waylon Jennings , Tommy Allsup , and Carl Bunch , were playing on the `` Winter Dance
Party '' tour across the United States Midwest . Rising artists Valens and Richardson had joined the tour , as well . The long journeys between venues on board
the cold , uncomfortable tour buses adversely affected the performers , with cases of flu and even frostbite . After stopping at Clear Lake to perform , and
frustrated by such conditions , Holly chose to charter a plane to reach their next venue in Moorhead , Minnesota .
</item 8>

<item 9>
On February 3, 1959, Buddy Holly, Ritchie Valens, “The Big Bopper” J.P. Richardson, and pilot Roger Peterson died when their plane crashed near Clear Lake,
Iowa. The musicians were touring the Midwest on the exhausting, cold “Winter Dance Party” bus tour. After a Clear Lake performance, Holly chartered a flight
from Mason City to reach the next venue in Moorhead, Minnesota. Don McLean later memorialized the tragedy as “The Day the
</item 9>

<item 10>
The Day the Music Died
wikipedia.org/w/index.php?title=The_Day_the_Music_Died&oldid=817312416 '' Categories : Aviation accidents and incidents in the United States in 1959 Aviation
accidents and incidents in Iowa Aviation accidents and incidents caused by pilot error Accidents and incidents involving the Beechcraft Bonanza 1959 in Iowa
1959 in American music English phrases Cerro Gordo County ,
</item 10>

<item 11>
The Day the Music Died
The musician 's son , Jay Perry , took the opportunity to have his father 's body re-examined to verify the original findings , and asked forensic
anthropologist William Bass to carry out the procedure . Among the rumors surrounding the accident that this second examination sought to verify was that an
accidental firearm discharge took place on board the aircraft and caused the crash , since two months after the event , a farmer had found at the crash site a .
22 ( 5.6 mm ) pistol known to have belonged to Buddy Holly . Another rumor had Richardson surviving the initial impact and crawling out of the aircraft in
search for help , prompted by the fact that his body was found farther from the wreckage than the other three . Bass and his team took several X-rays of
Richardson 's body and eventually concluded that the musician had indeed died instantly from extensive , nonsurvivable fractures to almost all of his bones ; no
traces of lead were found from any bullet . Coroner Smiley 's original report was , therefore , confirmed . In March 2015 , the National Transportation Safety
Board ( NTSB ) received a request to reopen the investigation into the accident . The request was made by L.J.
</item 11>

<item 12>
The Day the Music Died
The tail light was then observed gradually descending until it disappeared out of view . Around 1 : 00 am , when Peterson failed to make the expected radio
contact , repeated attempts to establish communication were made , at Dwyer 's request , by the radio operator , but they were all unsuccessful . Later that
morning , Dwyer , having heard no word from Peterson since his departure , took off in another airplane to retrace his planned route . Within minutes , at
around 9 : 35 am , he spotted the wreckage less than 6 mi ( 9.7 km ) northwest of the airport . The sheriff 's office , alerted by Dwyer , dispatched Deputy
Bill McGill , who drove to the crash site , a cornfield belonging to Albert Juhl . The Bonanza had impacted terrain at high speed , estimated to have been
around 170 mph ( 270 km / h ) , banked steeply to the right and in a nose - down attitude .
</item 12>

<item 13>
The Day the Music Died
In fact , no record exists of any name ever having been given to N3794N . The most widely accepted version of events was that Richardson had contracted flu
during the tour and asked Waylon Jennings for his seat on the plane . When Holly learned that Jennings was not going to fly , he said in jest : `` Well , I hope
your ol ' bus freezes up . '' Jennings responded : `` Well , I hope your ol ' plane crashes '' , a humorous but ill - fated response that haunted him for the
rest of his life . Ritchie Valens , who once had a fear of flying , asked Tommy Allsup for his seat on the plane . The two agreed to toss a coin to decide . Bob
Hale , a DJ with KRIB - AM , was working the concert that night and flipped the coin in the ballroom 's side - stage room shortly before the musicians departed
for the airport . Valens won the coin toss for the seat on the flight . In contradiction to the testimony of Allsup and Jennings , Dion has since said that
Holly approached him along with Valens and The Bopper to join the flight , not Holly 's bandmates .
</item 13>

<item 14>
On February 3, 1959, a Beechcraft Bonanza carrying Buddy Holly, Ritchie Valens, J.P. “The Big Bopper” Richardson, and pilot Roger Peterson crashed near Clear
Lake, Iowa, killing all four. Holly chartered the flight after the grueling, poorly organized Winter Dance Party tour’s buses repeatedly failed in extreme cold.
Investigators blamed spatial disorientation in poor weather and Peterson’s inadequate instrument qualifications. Richardson had taken Waylon Jennings’s seat;
Valens
</item 14>

<item 15>
The Day the Music Died
The request was made by L.J. Coon , a retired pilot from New England who felt that the conclusion of the 1959 investigation was inaccurate . Coon suspected a
possible failure of the right rudder , or a problem with the fuel system , as well as a possible improper weight distribution . Coon also argued that Peterson
may have tried to land the plane and that his efforts should be recognized . In April 2015 , the NTSB declined the request , citing that the evidence presented
by Coon was insufficient to merit the reconsideration of the original findings . Legacy ( edit ) Notification of victims ' families ( edit ) Following the
miscarriage suffered by Holly 's wife and the circumstances in which she was informed of his death , a policy was later adopted by authorities not to disclose
victims ' names until after their families have been informed . Memorials ( edit ) A memorial service for Roger Peterson was held at Redeemer Lutheran Church ,
Ventura , Iowa , on February 5 . A funeral was held the next day at St. Paul Lutheran Church in his hometown of Alta ; Peterson was buried in Buena Vista
Memorial Cemetery in nearby Storm Lake .
</item 15>

<item 16>
The Day the Music Died
The right wing tip had struck the ground first , sending the aircraft cartwheeling across the frozen field for 540 feet ( 160 m ) , before coming to rest
against a wire fence at the edge of Juhl 's property . The bodies of Holly and Valens had been ejected from the torn fuselage and lay near the wreckage .
Richardson 's body had been thrown over the fence and into the cornfield of Juhl 's neighbor Oscar Moffett , while pilot Peterson 's body was entangled in the
plane 's wreckage . With the rest of the entourage en route to Minnesota , ballroom manager Carroll Anderson , who had driven the party to the airport and
witnessed the plane 's takeoff , had to identify the bodies of the musicians . County coroner Ralph Smiley certified that all four victims died instantly ,
citing the cause of death as `` gross trauma to brain '' for the three artists and `` brain damage '' for the pilot . Aftermath ( edit ) Holly 's pregnant wife
, María Elena , learned of his death from the reports on television .
</item 16>

<item 17>
The plane struck its right wing on a frozen field, cartwheeled 540 feet, and stopped at a fence. Holly and Valens were ejected near the wreckage; Richardson was
thrown into a neighboring cornfield, while pilot Peterson remained tangled in the fuselage. Carroll Anderson identified the bodies. The coroner said all four
died instantly from severe brain trauma. Holly’s pregnant wife, María Elena, learned of his death on television.
</item 17>

<item 18>
The Day the Music Died
The rest of the party would have picked him up in Moorhead , saving him the journey in the bus and leaving him time to get some rest . Flight arrangements (
edit ) A V - tailed Bonanza similar to N3794N , the accident aircraft Surf Ballroom manager Anderson called Hubert Jerry Dwyer ( 1930 - 2016 ) , owner of the
Dwyer Flying Service , a company in Mason City , Iowa , to charter the plane to fly to Hector Airport in Fargo , the closest one to Moorhead . Flight
arrangements were made with Roger Peterson , a 21 - year - old local pilot described as a `` young married man who built his life around flying '' . The flying
service charged a fee of $36 per passenger for the flight on the 1947 single - engined , V - tailed Beechcraft 35 Bonanza ( registration N3794N ) , which could
seat three passengers plus the pilot . A popular misconception , originating from Don McLean 's eponymous song about the crash , was that the plane was called
American Pie . In fact , no record exists of any name ever having been given to N3794N .
</item 18>

<item 19>
The Day the Music Died
Richardson , who had the flu , swapped places with Jennings , taking his seat on the plane , while Allsup lost his seat to Valens on a coin toss . Soon after
takeoff , late at night and in poor , wintry weather conditions , the pilot lost control of the light aircraft , a Beechcraft Bonanza , which subsequently
crashed into a cornfield . Everyone on board was killed . The event has since been mentioned in various songs and films . A number of monuments have been
erected at the crash site and in Clear Lake , where an annual memorial concert is also held at the Surf Ballroom , the venue that hosted the artists ' last
performance . Contents ( hide ) 1 Background 2 Flight arrangements 3 Take - off and crash 4 Aftermath 5 Official investigation 6 Subsequent investigations 7
Legacy 7.1 Notification of victims ' families 7.2 Memorials 7.2. 1 Films 7.2. 2 Memorial concerts 7.2. 3 Monuments 7.2. 4 Roads 7.2.
</item 19>

<item 20>
On February 3, 1959, a Beechcraft Bonanza crashed into an Iowa cornfield shortly after takeoff in poor winter weather, killing everyone aboard. Buddy Holly’s
seat had been taken by J.P. Richardson, who was ill; Ritchie Valens won his seat in a coin toss with Tommy Allsup. Don McLean later called the tragedy “the Day
the Music Died” in “American Pie,” portraying it as a loss of early rock-and-roll innocence. Memorials
</item 20>
=== END ITEM id=89e6cc6fbbeabe7c ===

=== ITEM id=552bdeeadca72065 ===
Gold sentences and facts:
Sentence 0: Take action immediately upon hearing thunder . Anyone close enough to the storm to hear thunder can be struck by lightning . Avoid electrical appliances , including corded telephones . Cordless and wireless telephones are safe to use during a thunderstorm . Close and stay away from windows and doors , as glass can become a serious hazard in high wind . Do not bathe or shower , as plumbing conducts electricity . If driving , safely exit the roadway , turn on hazard lights , and park . Remain in the vehicle and avoid touching metal .
  Fact 0.0: Take action immediately upon hearing thunder.
  Fact 0.1: Anyone close enough to the storm to hear thunder can be struck by lightning.
  Fact 0.2: Avoid electrical appliances, including corded telephones.
  Fact 0.3: Cordless and wireless telephones are safe to use during a thunderstorm.
  Fact 0.4: Close and stay away from windows and doors.
  Fact 0.5: Glass can become a serious hazard in high wind.
  Fact 0.6: Do not bathe or shower.
  Fact 0.7: Plumbing conducts electricity.
  Fact 0.8: If driving, safely exit the roadway.
  Fact 0.9: If driving, turn on hazard lights.
  Fact 0.10: If driving, park.
  Fact 0.11: Remain in the vehicle and avoid touching metal.
Sentence 1: Take action immediately upon hearing thunder . Anyone close enough to the storm to hear thunder can be struck by lightning .
  Fact 1.0: Take action immediately upon hearing thunder.
  Fact 1.1: Anyone close enough to the storm to hear thunder can be struck by lightning.

Retrieved items:
<item 1>
Thunderstorm
Lightningsafety.noaa.gov. 2014 - 06 - 30 . Retrieved 2014 - 08 - 20 . Jump up ^ `` NWS JetStream -- Lightning Frequently Asked Questions '' . Srh.noaa.gov. 2014
- 06 - 28 . Retrieved 2014 - 08 - 20 . Jump up ^ `` You 're not safer crouching : Six things you did n't know about lightning '' . LA Times . Retrieved 2014 -
08 - 20 . Jump up ^ National Geographic Almanac of Geography , ISBN 0 - 7922 - 3877 - X , page 75 . Jump up ^ `` How many thunderstorms occur each year ? '' .
Thunderstorms . Sky Fire Productions . Archived from the original on 2007 - 07 - 11 . Retrieved 2006 - 08 - 23 . Jump up ^ National Weather Service JetStream (
2008 - 10 - 08 ) . `` Tropical Cyclone Hazards '' . National Weather Service Southern Region Headquarters .
</item 1>

<item 2>
Thunderstorm
Supercell thunderstorms are the strongest and most severe . Mesoscale convective systems formed by favorable vertical wind shear within the tropics and
subtropics can be responsible for the development of hurricanes . Dry thunderstorms , with no precipitation , can cause the outbreak of wildfires from the heat
generated from the cloud - to - ground lightning that accompanies them . Several means are used to study thunderstorms : weather radar , weather stations , and
video photography . Past civilizations held various myths concerning thunderstorms and their development as late as the 18th century . Beyond the Earth 's
atmosphere , thunderstorms have also been observed on the planets of Jupiter , Saturn , Neptune , and , probably , Venus .
</item 2>

<item 3>
Thunderstorm
Acid rain is also a frequent risk produced by lightning . Distilled water has a neutral pH of 7 . `` Clean '' or unpolluted rain has a slightly acidic pH of
about 5.2 , because carbon dioxide and water in the air react together to form carbonic acid , a weak acid ( pH 5.6 in distilled water ) , but unpolluted rain
also contains other chemicals . Nitric oxide present during thunderstorm phenomena , caused by the oxidation of atmospheric nitrogen , can result in the
production of acid rain , if nitric oxide forms compounds with the water molecules in precipitation , thus creating acid rain . Acid rain can damage
infrastructures containing calcite or certain other solid chemical compounds . In ecosystems , acid rain can dissolve plant tissues of vegetations and increase
acidification process in bodies of water and in soil , resulting in deaths of marine and terrestrial organisms . Hail ( edit ) Main article : Hail Hailstorm in
Bogotá , Colombia . Any thunderstorm that produces hail that reaches the ground is known as a hailstorm . Thunderclouds that are capable of producing hailstones
are often seen obtaining green coloration .
</item 3>

<item 4>
Thunderstorm
Mature stage ( edit ) Anvil - shaped thundercloud in the mature stage over Swifts Creek , Victoria In the mature stage of a thunderstorm , the warmed air
continues to rise until it reaches an area of warmer air and can rise no farther . Often this ' cap ' is the tropopause . The air is instead forced to spread
out , giving the storm a characteristic anvil shape . The resulting cloud is called cumulonimbus incus . The water droplets coalesce into larger and heavier
droplets and freeze to become ice particles . As these fall , they melt to become rain . If the updraft is strong enough , the droplets are held aloft long
enough to become so large that they do not melt completely but fall as hail . While updrafts are still present , the falling rain drags the surrounding air with
it , creating downdrafts as well . The simultaneous presence of both an updraft and a downdraft marks the mature stage of the storm and produces cumulonimbus
clouds . During this stage , considerable internal turbulence can occur within , which manifests as strong winds , severe lightning , and even tornadoes .
</item 4>

<item 5>
Thunderstorm
Safety ( edit ) While safety and preparedness often overlap , `` thunderstorm safety '' generally refers to what people should do during and after a storm . The
American Red Cross recommends that people follow these precautions if a storm is imminent or in progress : Take action immediately upon hearing thunder . Anyone
close enough to the storm to hear thunder can be struck by lightning . Avoid electrical appliances , including corded telephones . Cordless and wireless
telephones are safe to use during a thunderstorm . Close and stay away from windows and doors , as glass can become a serious hazard in high wind . Do not bathe
or shower , as plumbing conducts electricity . If driving , safely exit the roadway , turn on hazard lights , and park . Remain in the vehicle and avoid
touching metal . The NWS stopped recommending the `` lightning crouch '' in 2008 as it does n't provide a significant level of protection and will not
significantly lower the risk of being killed or injured from a nearby lightning strike . Frequent occurrences ( edit ) See also : United States rainfall
climatology A mild thunderstorm over Niagara Falls , Ontario .
</item 5>

<item 6>
Thunderstorm
These storms can produce large hail and powerful tornadoes . Thunderstorms are relatively uncommon along much of the West Coast of the United States , but they
occur with greater frequency in the inland areas , particularly the Sacramento and San Joaquin Valleys of California . In spring and summer , they occur nearly
daily in certain areas of the Rocky Mountains as part of the North American Monsoon regime . In the Northeast , storms take on similar characteristics and
patterns as the Midwest , but with less frequency and severity . During the summer , air - mass thunderstorms are an almost daily occurrence over central and
southern parts of Florida . Energy ( edit ) See also : Sprite ( lightning ) , Upper - atmospheric lightning , and St. Elmo 's fire How thunderstorms launch
particle beams into space If the quantity of water that is condensed in and subsequently precipitated from a cloud is known , then the total energy of a
thunderstorm can be calculated . In a typical thunderstorm , approximately 5 × 10 kg of water vapor are lifted , and the amount of energy released when this
condenses is 10 joules .
</item 6>

<item 7>
Thunderstorm
) Fog Convective condensation level ( CCL ) Lifted condensation level ( LCL ) Precipitation Water vapor Convection Convective available potential energy ( CAPE
) Convective inhibition ( CIN ) Convective instability Convective momentum transport Convective temperature ( T ) Equilibrium level ( EL ) Free convective layer
( FCL ) Helicity K Index Level of free convection ( LFC ) Lifted index ( LI ) Maximum parcel level ( MPL ) Bulk Richardson number ( BRN ) Temperature Dew point
( T ) Dew point depression Dry - bulb temperature Equivalent temperature ( T ) Forest fire weather index Haines Index Heat index Humidex Humidity Relative
humidity ( RH ) Mixing ratio Potential temperature ( θ ) Equivalent potential temperature ( θ ) Sea surface temperature ( SST ) Thermodynamic temperature Vapor
pressure Virtual temperature Wet - bulb temperature Wet - bulb potential temperature Wind chill Pressure Atmospheric pressure Baroclinity Barotropicity Pressure
gradient Pressure - gradient force ( PGF ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=Thunderstorm&oldid=821769562 '' Categories : Lightning
Atmospheric electricity Weather hazards to aircraft Microscale meteorology Severe weather and convection Storm Weather hazards Rain Hidden categories :
</item 7>

<item 8>
Thunderstorm
Hinduism recognizes Indra as the god of rain and thunderstorms . Christian doctrine accepted the ideas of Aristotle 's original work , called Meteorologica ,
that winds were caused by exhalations from the Earth and that fierce storms were the work of God . These ideas were still within the mainstream as late as the
18th century . Martin Luther was out walking when a thunderstorm began , causing him to pray to God for being saved and promising to become a monk . Outside of
Earth ( edit ) Thunderstorms , evidenced by flashes of lightning , on Jupiter have been detected and are associated with clouds where water may exist as both a
liquid and ice , suggesting that a similar mechanism may act as on Earth . ( Water is a polar molecule that can carry a charge , so it is capable of creating
the charge separation needed to produce lightning . ) These electrical discharges can be up to a thousand times as powerful as lightning on the Earth . The
water clouds can form thunderstorms driven by the heat rising from the interior . The clouds of Venus may also be capable of producing lightning ; some
observations suggest that the lightning rate is at least half of that on Earth .
</item 8>

<item 9>
Thunderstorm
As the rising air reaches its dew point temperature , water vapor condenses into water droplets or ice , reducing pressure locally within the thunderstorm cell
. Any precipitation falls the long distance through the clouds towards the Earth 's surface . As the droplets fall , they collide with other droplets and become
larger . The falling droplets create a downdraft as it pulls cold air with it , and this cold air spreads out at the Earth 's surface , occasionally causing
strong winds that are commonly associated with thunderstorms . Thunderstorms can form and develop in any geographic location but most frequently within the
mid-latitude , where warm , moist air from tropical latitudes collides with cooler air from polar latitudes . Thunderstorms are responsible for the development
and formation of many severe weather phenomena . Thunderstorms , and the phenomena that occur along with them , pose great hazards . Damage that results from
thunderstorms is mainly inflicted by downburst winds , large hailstones , and flash flooding caused by heavy precipitation . Stronger thunderstorm cells are
capable of producing tornadoes and waterspouts . There are four types of thunderstorms : single - cell , multi-cell cluster , multi-cell lines , and supercells
.
</item 9>

<item 10>
Thunderstorm
The National Weather Service ( NWS ) in the United States recommends several precautions that people should take if thunderstorms are likely to occur : Know the
names of local counties , cities , and towns , as these are how warnings are described . Monitor forecasts and weather conditions and know whether thunderstorms
are likely in the area . Be alert for natural signs of an approaching storm . Cancel or reschedule outdoor events ( to avoid being caught outdoors when a storm
hits ) . Take action early so you have time to get to a safe place . Get inside a substantial building or hard - topped metal vehicle before threatening weather
arrives . If you hear thunder , get to the safe place immediately . Avoid open areas like hilltops , fields , and beaches , and do n't be or be near the tallest
objects in an area when thunderstorms are occurring . Do n't shelter under tall or isolated trees during thunderstorms . If in the woods , put as much distance
between you and any trees during thunderstorms . If in a group , spread out so that you increase the chances for survivors who could come to the aid of any
victims from a lightning strike .
</item 10>

<item 11>
Thunderstorm
Archived from the original on 2009 - 06 - 21 . Retrieved 2009 - 08 - 28 . ^ Jump up to : John E. Oliver ( 2005 ) . Encyclopedia of World Climatology . Springer
. p. 401 . ISBN 978 - 1 - 4020 - 3264 - 6 . Retrieved 2009 - 08 - 28 . Jump up ^ Dongxia Liu ; Guili Feng & Shujun Wu ( February 2009 ) . `` The characteristics
of cloud - to - ground lightning activity in hailstorms over northern China '' . Atmospheric Research . 91 ( 2 -- 4 ) : 459 -- 465 . Bibcode : 2009AtmRe ... 91
... 459L . doi : 10.1016 / j. atmosres. 2008.06. 016 . Jump up ^ Damir Počakal ; Željko Večenaj & Janez Štalec ( 2009 ) .
</item 11>

<item 12>
Thunderstorm
Retrieved 2009 - 09 - 09 . Jump up ^ Charles H. Paxton ; J. Colson & N. Carlisle ( 2008 ) . `` P2. 13 Florida lightning deaths and injuries 2004 -- 2007 '' .
American Meteorological Society . Retrieved 2009 - 09 - 05 . Jump up ^ G.E. Likens ; W.C. Keene ; J.M. Miller & J.N. Galloway ( 1987 ) . `` Chemistry of
precipitation from a remote , terrestrial site in Australia '' . Journal of Geophysical Research . 92 ( 13 ) : 299 -- 314 . Bibcode : 1987JGR ... 92 ... 299R .
doi : 10.1029 / JA092iA01p00299 . Jump up ^ Joel S. Levine ; Tommy R. Augustsson ; Iris C. Andersont ; James M. Hoell Jr . & Dana A. Brewer ( 1984 ) . ``
Tropospheric sources of NOx : Lightning and biology '' . Atmospheric Environment.
</item 12>

<item 13>
Thunderstorm
doi : 10.1111 / cea. 12709 . PMID 26765082 ^ Jump up to : American Red Cross . `` Thunderstorm Safety Checklist '' ( PDF ) . American Red Cross . Retrieved 24
August 2011 . ^ Jump up to : National Weather Service Weather Forecast Office . `` Thunderstorm '' . Severe Weather Preparedness Information . Albuquerque , NM
: NOAA . Retrieved 24 August 2011 . Jump up ^ Federal Emergency Management Agency . `` Thunderstorms and Lightning '' . Ready . US Department of Homeland
Security . Archived from the original on 23 June 2011 . Retrieved 24 August 2011 . ^ Jump up to : Federal Emergency Management Agency . `` What to Do Before a
Thunderstorm '' . US Department of Homeland Security . Archived from the original on 20 August 2011 . Retrieved 24 August 2011 . ^ Jump up to : `` NWS Lightning
Safety Myths '' . Lightningsafety.noaa.gov. 2014 - 06 - 30 .
</item 13>

<item 14>
Thunderstorm
Motion ( edit ) Thunderstorm line viewed in reflectivity ( dBZ ) on a plan position indicator radar display The two major ways thunderstorms move are via
advection of the wind and propagation along outflow boundaries towards sources of greater heat and moisture . Many thunderstorms move with the mean wind speed
through the Earth 's troposphere , the lowest 8 kilometres ( 5.0 mi ) of the Earth 's atmosphere . Weaker thunderstorms are steered by winds closer to the Earth
's surface than stronger thunderstorms , as the weaker thunderstorms are not as tall . Organized , long - lived thunderstorm cells and complexes move at a right
angle to the direction of the vertical wind shear vector . If the gust front , or leading edge of the outflow boundary , races ahead of the thunderstorm , its
motion will accelerate in tandem . This is more of a factor with thunderstorms with heavy precipitation ( HP ) than with thunderstorms with low precipitation (
LP ) . When thunderstorms merge , which is most likely when numerous thunderstorms exist in proximity to each other , the motion of the stronger thunderstorm
normally dictates the future motion of the merged cell .
</item 14>

<item 15>
Thunderstorm
Radio pulses produced by cosmic rays are being used to study how electric charges develop within thunderstorms . More organized meteorological projects such as
VORTEX2 use an array of sensors , such as the Doppler on Wheels , vehicles with mounted automated weather stations , weather balloons , and unmanned aircraft to
investigate thunderstorms expected to produce severe weather . Lightning is detected remotely using sensors that detect cloud - to - ground lightning strokes
with 95 percent accuracy in detection and within 250 metres ( 820 ft ) of their point of origin . Mythology and religion ( edit ) Thunderstorms strongly
influenced many early civilizations . Greeks believed that they were battles waged by Zeus , who hurled lightning bolts forged by Hephaestus . Some American
Indian tribes associated thunderstorms with the Thunderbird , who they believed was a servant of the Great Spirit . The Norse considered thunderstorms to occur
when Thor went to fight Jötnar , with the thunder and lightning being the effect of his strikes with the hammer Mjölnir . Hinduism recognizes Indra as the god
of rain and thunderstorms .
</item 15>

<item 16>
Thunderstorm
Thunderstorm - wikipedia Thunderstorm Jump to : navigation , search `` Electrical storm '' redirects here . For other uses , see Electrical storm (
disambiguation ) . `` TSTM '' redirects here . For the musical ensemble , see Thirty Seconds to Mars . For other uses , see Thunderstorm ( disambiguation ) .
Thunderstorm A thunderstorm over Corfu . Sign A large cumulonimbus cloud with lightning and thunder . Type Severe Cloud of origin Cumulonimbus .
</item 16>

<item 17>
Thunderstorm
Typically , if there is little wind shear , the storm will rapidly enter the dissipating stage and ' rain itself out ' , but , if there is sufficient change in
wind speed or direction , the downdraft will be separated from the updraft , and the storm may become a supercell , where the mature stage can sustain itself
for several hours . Dissipating stage ( edit ) A thunderstorm in an environment with no winds to shear the storm or blow the anvil in any one direction In the
dissipation stage , the thunderstorm is dominated by the downdraft . If atmospheric conditions do not support super cellular development , this stage occurs
rather quickly , approximately 20 -- 30 minutes into the life of the thunderstorm . The downdraft will push down out of the thunderstorm , hit the ground and
spread out . This phenomenon is known as a downburst . The cool air carried to the ground by the downdraft cuts off the inflow of the thunderstorm , the updraft
disappears and the thunderstorm will dissipate .
</item 17>

<item 18>
Thunderstorm
The stronger the mean wind , the less likely other processes will be involved in storm motion . On weather radar , storms are tracked by using a prominent
feature and tracking it from scan to scan . Back - building thunderstorm ( edit ) A back - building thunderstorm , commonly referred to as a training
thunderstorm , is a thunderstorm in which new development takes place on the upwind side ( usually the west or southwest side in the Northern Hemisphere ) ,
such that the storm seems to remain stationary or propagate in a backward direction . Though the storm often appears stationary on radar , or even moving upwind
, this is an illusion . The storm is really a multi-cell storm with new , more vigorous cells that form on the upwind side , replacing older cells that continue
to drift downwind . When this happens , catastrophic flooding is possible . In Rapid City , South Dakota , in 1972 , an unusual alignment of winds at various
levels of the atmosphere combined to produce a continuously training set of cells that dropped an enormous quantity of rain upon the same area , resulting in
devastating flash flooding . A similar event occurred in Boscastle , England , on 16 August 2004 .
</item 18>

<item 19>
Thunderstorm
While larger pollen grains are usually filtered by hairs in the nose , the smaller pollen fragments are able to pass through and enter the lungs , triggering
the asthma attack . Safety precautions ( edit ) See also : Emergency management and Tornado preparedness Most thunderstorms come and go fairly uneventfully ;
however , any thunderstorm can become severe , and all thunderstorms , by definition , present the danger of lightning . Thunderstorm preparedness and safety
refers to taking steps before , during , and after a thunderstorm to minimize injury and damage . Preparedness ( edit ) Preparedness refers to precautions that
should be taken before a thunderstorm . Some preparedness takes the form of general readiness ( as a thunderstorm can occur at any time of the day or year ) .
Preparing a family emergency plan , for example , can save valuable time if a storm arises quickly and unexpectedly . Preparing the home by removing dead or
rotting limbs and trees , which can be blown over in high winds , can also significantly reduce the risk of property damage and personal injury .
</item 19>

<item 20>
Thunderstorm
A similar event occurred in Boscastle , England , on 16 August 2004 . Hazards ( edit ) Each year , many people are killed or seriously injured by severe
thunderstorms despite the advance warning . While severe thunderstorms are most common in the spring and summer , they can occur at just about any time of the
year . Cloud - to - ground lightning ( edit ) See also : Lightning strike and Wildfire A return stroke , cloud - to - ground lightning strike during a
thunderstorm . Cloud - to - ground lightning frequently occurs within the phenomena of thunderstorms and have numerous hazards towards landscapes and
populations . One of the more significant hazards lightning can pose is the wildfires they are capable of igniting . Under a regime of low precipitation ( LP )
thunderstorms , where little precipitation is present , rainfall can not prevent fires from starting when vegetation is dry as lightning produces a concentrated
amount of extreme heat . Direct damage caused by lightning strikes occurs on occasion . In areas with a high frequency for cloud - to - ground lightning , like
Florida , lightning causes several fatalities per year , most commonly to people working outside . Acid rain is also a frequent risk produced by lightning .
</item 20>
=== END ITEM id=552bdeeadca72065 ===
