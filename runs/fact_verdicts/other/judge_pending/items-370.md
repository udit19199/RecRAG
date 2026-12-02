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

=== ITEM id=1706794d293aa2a8 ===
Gold sentences and facts:
Sentence 0: In graph theory , a loop ( also called a self - loop or a `` buckle '' ) is an edge that connects a vertex to itself . A simple graph contains no loops .
  Fact 0.0: In graph theory, a loop is an edge that connects a vertex to itself
  Fact 0.1: A loop is also called a self-loop
  Fact 0.2: A loop is also called a buckle
  Fact 0.3: A simple graph contains no loops

Retrieved items:
<item 1>
Loop (graph theory)
ISBN 1 - 58488 - 291 - 3 . External links ( edit ) This article incorporates public domain material from the NIST document : Black , Paul E. `` Self loop '' .
Dictionary of Algorithms and Data Structures . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Loop_(graph_theory)&oldid=815655329 '' Categories :
Graph theory Talk Contents About Wikipedia Català Deutsch Español Esperanto Français Polski Português Русский Simple English Українська 3 more Edit links This
page was last edited on 16 December 2017 , at 05 : 43 . About Wikipedia
</item 1>

<item 2>
Vanishing point
Using perspective pinhole projections , a point on L projected on the image plane will have coordinates defined as , x ′ = f x / z = f d − bz / az y ′ = f y / z
= f c / z This is the parametric representation of the image L ′ of the line L with z as the parameter . When z → − ∞ it stops at the point ( x ′ , y ′ ) = ( −
fb / a , 0 ) on the x ′ axis of the image plane . This is the vanishing point corresponding to all parallel lines with slope − b / a in the plane π . All
vanishing points associated with different lines with different slopes belonging to plane π will lie on the x ′ axis , which in this case is the horizon line .
2 . Let A , B , and C be three mutually orthogonal straight lines in space and v ≡ ( x , y , f ) , v ≡ ( x , y , f ) , v ≡ ( x , y , f ) be the three
corresponding vanishing points respectively .
</item 2>

<item 3>
Vanishing point
The horizon line is a theoretical line that represents the eye level of the observer . If the object is below the horizon line , its vanishing lines angle up to
the horizon line . If the object is above , they slope down . All vanishing lines end at the horizon line . Properties of vanishing points ( edit ) 1 .
Projections of two sets of parallel lines lying in some plane π appear to converge , i.e. the vanishing point associated with that pair , on a horizon line , or
vanishing line H formed by the intersection of the image plane with the plane parallel to π and passing through the pinhole . Proof : Consider the ground plane
π , as y = c which is , for the sake of simplicity , orthogonal to the image plane . Also , consider a line L that lies in the plane π , which is defined by the
equation ax + bz = d .
</item 3>

<item 4>
Vanishing point
With the assumption that the environment consists of objects with only parallel or perpendicular sides , also called Lego - land , using vanishing points
constructed in a single image of the scene they recovered the 3D geometry of the scene . Similar ideas are also used in the field of robotics , mainly in
navigation and autonomous vehicles , and in areas concerned with object detection . See also ( edit ) Graphical projection References ( edit ) ^ Jump up to :
Kirsti Andersen ( 2007 ) Geometry of an Art , p. xxx , Springer , ISBN 0 - 387 - 25961 - 9 ^ Jump up to : B. Caprile , V. Torre ( 1 ) `` Using Vanishing Points
for Camera Calibration '' , International Journal of Computer Vision , Volume 4 , Issue 2 , pp. 127 - 139 , March 1990 Jump up ^ H. Ditton ( 1712 ) Treatise on
Perspective , p 45 Jump up ^ S.T. Barnard ' Interpreting Perspective Images `` , Artificial Intelligence 21 , 1983 , pp.
</item 4>

<item 5>
Optic chiasm
Optic chiasm - wikipedia Optic chiasm Jump to : navigation , search For other meanings of `` chiasm '' , see Chiasm . Optic chiasma Brain viewed from below ;
the front of the brain is above . Visual pathway with optic chiasm ( X shape ) is shown in red ( 1543 image from Andreas Vesalius ' Fabrica ) Optic nerves ,
chiasm , and optic tracts Details Part of Visual system Identifiers Latin chiasma opticum MeSH A08. 800.800. 120.680. 600 NeuroLex ID Optic chiasm TA A14. 1.08.
403 FMA 62045 Anatomical terms of neuroanatomy ( edit on Wikidata ) The optic chiasm or optic chiasma ( / ɒptɪk kaɪæzəm / ; Greek χίασμα , `` crossing '' , from
the Greek χιάζω ' to mark with an X ' , after the Greek letter ' Χ ' , chi ) is the part of the brain where the optic nerves partially cross .
</item 5>

<item 6>
Typeface anatomy
ij each have a dot , jot , or tittle . Angles of strokes are called apices if at the top and vertices if at the bottom . w has one apex and two vertices ; v has
one vertex . The font shown in the example is stressed : strokes have varying widths . In this example , the stroke at the top of the g is thinner at the top
and bottom than on the sides -- a vertical stress . Terminals ( edit ) The terminals ( ends ) of instrokes and outstrokes often end in serif or sans - serif . A
seriffed terminal may be described as a wedge , bulbous , teardrop , slab , etc. , depending on the design of the type . Sorting typefaces can be practical
based on its look . A clue feature is to define the serif style . Some designs also have spurs , which are smaller than serifs and appear on angles rather than
at a terminal , as on e or G . Space ( edit ) Areas of negative space ( white space ) formed by straight or curved strokes are called counters . Closed counters
are found in abdegopq ABDOPQR , and open counters in acefhmnrstu .
</item 6>

<item 7>
Vanishing point
This is one - point perspective . Similarly , when the image plane intersects two world - coordinate axes , lines parallel to those planes will meet at infinity
and form two vanishing points . This is called two - point perspective . In three - point perspective the image plane intersects the x , y , and z axes and
therefore lines parallel to these axes intersect , resulting in three different vanishing points . See also : Property 1 below Theorem ( edit ) The vanishing
point theorem is the principal theorem in the science of perspective . It says that the image in a picture plane π of a line L in space , not parallel to the
picture , is determined by its intersection with π and its vanishing point . Some authors have used the phrase , `` the image of a line includes its vanishing
point '' . Guidobaldo del Monte gave several verifications , and Humphry Ditton called the result the `` main and Great Proposition '' . Brook Taylor wrote the
first book in English on perspective in 1714 , which introduced the term `` vanishing point '' and was the first to fully explain the geometry of multipoint
perspective , and historian Kirsti Andersen compiled these observations .
</item 7>

<item 8>
Loop (graph theory)
Such a graph is called a bouquet . Contents ( hide ) 1 Degree 2 See also 3 References 4 External links Degree ( edit ) For an undirected graph , the degree of a
vertex is equal to the number of adjacent vertices . A special case is a loop , which adds two to the degree . This can be understood by letting each connection
of the loop edge count as its own adjacent vertex . In other words , a vertex with a loop `` sees '' itself as an adjacent vertex from both ends of the edge
thus adding two , not one , to the degree . For a directed graph , a loop adds one to the in degree and one to the out degree . See also ( edit ) Loops in Graph
Theory Cycle ( graph theory ) Graph theory Glossary of graph theory Loops in Topology Möbius ladder Möbius strip Strange loop Klein bottle References ( edit )
Balakrishnan , V.K. ; Graph Theory , McGraw - Hill ; 1 edition ( February 1 , 1997 ) . ISBN 0 - 07 - 005489 - 4 .
</item 8>

<item 9>
Vanishing point
Vanishing point - wikipedia Vanishing point Jump to : navigation , search For other uses , see Vanishing point ( disambiguation ) . A vanishing point can be
seen at the far end of this railroad . A vanishing point is a point on the image plane of a perspective drawing where the two - dimensional perspective
projections ( or drawings ) of mutually parallel lines in three - dimensional space appear to converge . When the set of parallel lines is perpendicular to a
picture plane , the construction is known as one - point perspective , and their vanishing point corresponds to the oculus , or `` eye point '' , from which the
image should be viewed for correct perspective geometry . Traditional linear drawings use objects with one to three sets of parallels , defining one to three
vanishing points . Part of a series on Graphical projection Planar ( show ) Parallel projection Orthographic projection Multiview projection Axonometric
projection Isometric projection Oblique projection Perspective projection Curvilinear perspective Reverse perspective Views ( show ) 2.
</item 9>

<item 10>
Vanishing point
She notes , in terms of projective geometry , the vanishing point is the image of the point at infinity associated with L , as the sightline from O through the
vanishing point is parallel to L . Vanishing line ( edit ) As a vanishing point originates in a line , so a vanishing line originates in a plane α that is not
parallel to the picture π . Given the eye point O , and β the plane parallel to α and lying on O , then the vanishing line of α is β ∩ π . For example , when α
is the ground plane and β is the horizon plane , then the vanishing line of α is the horizon line β ∩ π . Anderson notes , `` Only one particular vanishing line
occurs , often referred to as the `` horizon '' . To put it simply , the vanishing line of some plane , say α , is obtained by the intersection of the image
plane with another plane , say β , parallel to the plane of interest ( α ) , passing through the camera center . For different sets of lines parallel to this
plane α , their respective vanishing points will lie on this vanishing line .
</item 10>

<item 11>
Loop (graph theory)
ISBN 0 - 07 - 005489 - 4 . Bollobás , Béla ; Modern Graph Theory , Springer ; 1st edition ( August 12 , 2002 ) . ISBN 0 - 387 - 98488 - 7 . Diestel , Reinhard ;
Graph Theory , Springer ; 2nd edition ( February 18 , 2000 ) . ISBN 0 - 387 - 98976 - 5 . Gross , Jonathon L , and Yellen , Jay ; Graph Theory and Its
Applications , CRC Press ( December 30 , 1998 ) . ISBN 0 - 8493 - 3982 - 0 . Gross , Jonathon L , and Yellen , Jay ; ( eds ) ; Handbook of Graph Theory . CRC (
December 29 , 2003 ) . ISBN 1 - 58488 - 090 - 2 . Zwillinger , Daniel ; CRC Standard Mathematical Tables and Formulae , Chapman & Hall / CRC ; 31st edition (
November 27 , 2002 ) .
</item 11>

<item 12>
Vanishing point
A , B , C , D and V are points on the image , their separation given in pixels ; A ' , B ' , C ' and D ' are in the real world , their separation in metres . In
( 1 ) , the width of the side street , W is computed from the known widths of the adjacent shops . In ( 2 ) , the width of only one shop is needed because a
vanishing point , V is visible . Camera calibration : The vanishing points of an image contain important information for camera calibration . Various
calibration techniques have been introduced using the properties of vanishing points to find intrinsic and extrinsic calibration parameters . 3D reconstruction
: A man - made environment has two main characteristics -- several lines in the scene are parallel , and a number of edges present are orthogonal . Vanishing
points aid in comprehending the environment . Using sets of parallel lines in the plane , the orientation of the plane can be calculated using vanishing points
. Torre and Coelho performed extensive investigation in the use of vanishing points to implement a full system .
</item 12>

<item 13>
Typeface anatomy
The close counter in e is also named eye . Angles of white space , as in w , are corners ( w has three corners ) ; the term is not used for angles of strokes .
The small corner formed by a serif , whether curved or angular , is called the serif bracket . Proportions ( edit ) A subtle change in proportion impacts weight
, perception , measure , and legibility . The letterform height compared to its stroke width modifies the aspect ; this slight change in weight sometimes helps
to create emphasis . The disparity between thick and thin strokes , known as stress , alters optical perception . As an example , the initial san serif
typefaces used a constantly thin stroke . The technological advances allow drawing thinner strokes . Condense type occupies less space than expanded type , then
the text written on a page can be reduced to half a page. The capline and x-height ratio improve or decrease word legibility . Metal type era ( edit ) During
the late metal type period , many fonts ( particularly in American typefounding ) were issued to `` common line '' . This meant that they were made to
standardised proportions , so that fonts of different typefaces could be mixed with no difficulty .
</item 13>

<item 14>
Vanishing point
If we know the coordinates of one of these points , say v , and the direction of a straight line on the image plane , which passes through a second point , say
v , we can compute the coordinates of both v and v 3 . Let A , B , and C be three mutually orthogonal straight lines in space and v ≡ ( x , y , f ) , v ≡ ( x ,
y , f ) , v ≡ ( x , y , f ) be the three corresponding vanishing points respectively . The orthocenter of the triangle with vertices in the three vanishing
points is the intersection of the optical axis and the image plane . Curvilinear and reverse perspective ( edit ) A curvilinear perspective is a drawing with
either 4 or 5 vanishing points . In 5 - point perspective the vanishing points are mapped into a circle with 4 vanishing points at the cardinal headings N , W ,
S , E and one at the circle 's origin . A reverse perspective is a drawing with vanishing points that are placed outside the painting with the illusion that
they are `` in front of '' the painting . Single point perspective projection . Double point perspective projection .
</item 14>

<item 15>
Vanishing point
5 D Bird 's - eye view Cross section Cutaway drawing Exploded view drawing Fisheye lens Panorama Worm 's - eye view Zoom lens Topics ( show ) 3D projection
Anamorphosis Axonometry Computer graphics Computer - aided design Descriptive geometry Engineering drawing Map projection Picture plane Plans ( drawings )
Projection ( linear algebra ) Projection plane Projective geometry Stereoscopy Technical drawing Vanishing point Video game graphics Viewing frustum Contents (
hide ) 1 Vector notation 2 Theorem 3 Vanishing line 4 Properties of vanishing points 5 Curvilinear and reverse perspective 6 Detection of vanishing points 7
Applications of vanishing points 8 See also 9 References 10 External links Vector notation ( edit ) A 2D construction of perspective viewing , showing the
formation of a vanishing point The vanishing point may also be referred to as the `` direction point '' , as lines having the same directional vector , say D ,
will have the same vanishing point or converge at the same vanishing points .
</item 15>

<item 16>
Loop (graph theory)
Loop ( graph Theory ) - wikipedia Loop ( graph Theory ) Jump to : navigation , search A graph with a loop on vertex 1 In graph theory , a loop ( also called a
self - loop or a `` buckle '' ) is an edge that connects a vertex to itself . A simple graph contains no loops . Depending on the context , a graph or a
multigraph may be defined so as to either allow or disallow the presence of loops ( often in concert with allowing or disallowing multiple edges between the
same vertices ) : Where graphs are defined so as to allow loops and multiple edges , a graph without loops or multiple edges is often distinguished from other
graphs by calling it a `` simple graph '' . Where graphs are defined so as to disallow loops and multiple edges , a graph that does have loops or multiple edges
is often distinguished from the graphs that satisfy these constraints by calling it a `` multigraph '' or `` pseudograph '' . In a graph with one vertex , all
edges must be loops . Such a graph is called a bouquet .
</item 16>

<item 17>
Drawing
Typically this convergence point is somewhere along the horizon , as buildings are built level with the flat surface . When multiple structures are aligned with
each other , such as buildings along a street , the horizontal tops and bottoms of the structures typically converge at a vanishing point . When both the fronts
and sides of a building are drawn , then the parallel lines forming a side converge at a second point along the horizon ( which may be off the drawing paper . )
This is a two - point perspective . Converging the vertical lines to a third point above or below the horizon then produces a three - point perspective . Depth
can also be portrayed by several techniques in addition to the perspective approach above . Objects of similar size should appear ever smaller the further they
are from the viewer . Thus the back wheel of a cart appears slightly smaller than the front wheel . Depth can be portrayed through the use of texture . As the
texture of an object gets further away it becomes more compressed and busy , taking on an entirely different character than if it was close . Depth can also be
portrayed by reducing the contrast in more distant objects , and by making their colors less saturated .
</item 17>

<item 18>
Vanishing point
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 18>

<item 19>
Vanishing point
say D , will have the same vanishing point or converge at the same vanishing points . Mathematically , let q ≡ ( x , y , f ) be a point lying on the image plane
, where f is the focal length ( of the camera associated with the image ) , and let v ≡ ( x / h , y / h , f / h ) be the unit vector associated with q , where h
= √ x + y + f . If we consider a straight line in space S with the unit vector n ≡ ( n , n , n ) and its vanishing point v , the unit vector associated with v
is equal to n , assuming both are assumed to point towards the image plane . When the image plane is parallel to two world - coordinate axes , lines parallel to
the axis which is cut by this image plane will meet at infinity i.e. at the vanishing point . Lines parallel to the other two axes will not form vanishing
points as they are parallel to the image plane . This is one - point perspective .
</item 19>

<item 20>
Vanishing point
A line segment on the image corresponds to a great circle on this sphere , and the vanishing point in the image is mapped to a point . The Gaussian sphere has
accumulator cells that increase when a great circle passes through them , i.e. in the image a line segment intersects the vanishing point . Several
modifications have been made since , but one of the most efficient techniques was using the Hough Transform , mapping the parameters of the line segment to the
bounded space . Cascaded Hough Transforms have been applied for multiple vanishing points . The process of mapping from the image to the bounded spaces causes
the loss of the actual distances between line segments and points . In the search step , the accumulator cell with the maximum number of line segments passing
through it is found . This is followed by removal of those line segments , and the search step is repeated until this count goes below a certain threshold . As
more computing power is now available , points corresponding to two or three mutually orthogonal directions can be found . Applications of vanishing points (
edit ) Use of cross-ratios in projective geometry to measure real - world dimensions of features depicted in a perspective projection .
</item 20>
=== END ITEM id=1706794d293aa2a8 ===

=== ITEM id=46561fcfd40184c6 ===
Gold sentences and facts:
Sentence 0: Jerome John Garcia (August 1, 1942 – August 9, 1995) was an American singer-songwriter and guitarist, best known for his work as the lead guitarist and as a vocalist with the band the Grateful Dead, which came to prominence during the counterculture era in the 1960s.
  Fact 0.0: Jerome John Garcia was born August 1, 1942.
  Fact 0.1: Jerome John Garcia died August 9, 1995.
  Fact 0.2: Jerome John Garcia was an American singer-songwriter.
  Fact 0.3: Jerome John Garcia was an American guitarist.
  Fact 0.4: Jerome John Garcia was best known for his work as the lead guitarist of the Grateful Dead.
  Fact 0.5: Jerome John Garcia was best known for his work as a vocalist with the Grateful Dead.
  Fact 0.6: The Grateful Dead came to prominence during the counterculture era in the 1960s.
Sentence 1: Joe Gooch (born 3 May 1977) was Ten Years After's most recent lead vocalist and lead guitarist.
  Fact 1.0: Joe Gooch was born 3 May 1977.
  Fact 1.1: Joe Gooch was Ten Years After's most recent lead vocalist.
  Fact 1.2: Joe Gooch was Ten Years After's most recent lead guitarist.

Retrieved items:
<item 1>
The Promised Land (Sagol 59 album)
The Promised Land: The Grateful Dead / Jerry Garcia Hebrew Project is a 2015 album by Sagol 59 and Ami Yares, featuring Hebrew language covers of songs by The
Grateful Dead and Jerry Garcia.

 It was released on April 17, 2015.

 The album was followed, in August 2015, by "The Promised Land Acoustic Sessions" EP, which contained four additional recordings: Hebrew renditions of "Ripple",
"Brown Eyed Women", "Friend of The Devil" and "Ship Of Fools".

 "The Pita Tapes" followed in March 2016, containing two unreleased demo recordings of songs often covered by The Grateful Dead and Garcia (Merle Haggard's
"Mama Tried" and Johnny Russell's "Catfish John").

 A nine-track limited edition Vinyl LP was released on April 2016.

 On August 1, 2016, studio recordings of "Deep Elem Blues" and "Half-Step Mississippi Uptown Toodeloo" were released digitally, to coincide with Garcia's
birthday.
</item 1>

<item 2>
Joe Gooch
Joe Gooch (born 3 May 1977) was Ten Years After's most recent lead vocalist and lead guitarist.
</item 2>

<item 3>
Roger Garis
Roger (Carroll) Garis, ((1901--) 10, 1901 – (1967--) 30, 1967 ) was an American author known as a writer for magazines and the author of "The Outboard Boys"
series of books.

 Roger also wrote several books under pseudonyms for the Stratemeyer Syndicate, as his parents did (see My Father Was Uncle Wiggily for further details).
</item 3>

<item 4>
Cats Under the Stars
Cats Under the Stars is an album by the Jerry Garcia Band.

 Released in 1978, it is the only studio album credited to the band.

 It was Jerry Garcia's first album on the Arista label and his first LP using the band name Jerry Garcia Band.

 It includes only one song that was performed by the Grateful Dead.

 Keith and Donna Godchaux, who were at the time members of the Garcia Band, contributed to the music.
</item 4>

<item 5>
Sandy Rothman
Sandy Rothman (born January 30, 1946, Miami, Florida) is a San Francisco Bay Area bluegrass multi-instrumentalist and record producer.

 He plays mandolin, dobro and banjo, and he also sings.

 Rothman was a friend and colleague of Grateful Dead bandleader Jerry Garcia, and a member of the Jerry Garcia Acoustic Band.

 He played bluegrass with Garcia and David Nelson as the Black Mountain Boys in 1964, and has played with Bill Monroe and his Blue Grass Boys, Earl Taylor, Red
Allen, Jimmie Skinner, Larry Sparks, the Kentucky Colonels, Country Joe McDonald, Kathy Kallick and Clarence White, among other musicians.

 He has been described as "one of the chief biscuits when and where bluegrass music is discussed, scribed, or performed in northern California."
</item 5>

<item 6>
George Thorogood
George Thorogood (born February 24, 1950) is an American musician, singer and songwriter from Wilmington, Delaware.

 His "high-energy boogie-blues" sound became a staple of 1980s rock radio, with hits like his original songs "Bad to the Bone" and "I Drink Alone".

 He has also helped popularize older songs by American icons, such as "Move It on Over", "Who Do You Love?

", and "House Rent Boogie/One Bourbon, One Scotch, One Beer", which became staples of classic rock radio.
</item 6>

<item 7>
Goffman (disambiguation)
Erving Goffman (1922–1982) was a Canadian sociologist
</item 7>

<item 8>
Go Too
Go Too (1977) is Go's third album.

 Go was founded by Stomu Yamashta, Steve Winwood and Michael Shrieve.

 For this album, Jess Roden replaced Steve Winwood (who had left the group).

 The style of the music became modified accordingly.

 In addition, Linda Lewis was hired as a singer.

 Together with Paul Jackson, Jr. and the orchestra of Martyn Ford the album unified various soundscapes.
</item 8>

<item 9>
Howard R. Garis
Howard Roger Garis ((1873--) 25, 1873 – (1962--) 6, 1962 ) was an American author, best known for a series of books, published under his own name, that featured
the character of Uncle Wiggily Longears, an engaging elderly rabbit.

 Garis and his wife were possibly the most prolific children's authors of the early 20th century.

 Many of his books were illustrated by Lansing Campbell.
</item 9>

<item 10>
Sunshine Becker
Sunshine Becker (born Sunshine Flower Garcia on July 1, 1972) is an American singer who performed backing vocals for the band Furthur.

 Despite her maiden name, Garcia, she is not related to Jerry Garcia, an incorrect assumption made by some because of her involvement with Furthur, a
post-Garcia incarnation of the Grateful Dead.

 Similarly, despite her first name, Sunshine, she is not to be confused with Sunshine Kesey, daughter of Ken Kesey and Carolyn Adams (aka Mountain Girl or MG),
Jerry Garcia's second wife.
</item 10>

<item 11>
Sugaree
"Sugaree" is a song written by long-time Grateful Dead lyricist Robert Hunter and composed by guitarist Jerry Garcia.

 It was written for Jerry Garcia's first solo album "Garcia", which was released in January 1972.

 As with the songs on the rest of the album, Garcia plays every instrument himself (except drums, played by Bill Kreutzmann), including acoustic guitar, bass
guitar, and an electric guitar played through a Leslie speaker.
</item 11>

<item 12>
Joey Bishop
Joseph Abraham Gottlieb (February 3, 1918 – October 17, 2007), known professionally as Joey Bishop, was an American entertainer who appeared on television as
early as 1948 and eventually starred in his own weekly comedy series playing a talk show host, then later hosted a late night talk show.

 He later became a member of the "Rat Pack" with Frank Sinatra, Peter Lawford, Sammy Davis, Jr., and Dean Martin.
</item 12>

<item 13>
Jerry Garcia
Jerome John Garcia (August 1, 1942 – August 9, 1995) was an American singer-songwriter and guitarist, best known for his work as the lead guitarist and as a
vocalist with the band the Grateful Dead, which came to prominence during the counterculture era in the 1960s.

 Although he disavowed the role, Garcia was viewed by many as the leader or "spokesman" of the group.
</item 13>

<item 14>
Gary Johnson
Gary Earl Johnson (born January 1, 1953) is an American businessman, author, and politician.

 He was the 29th Governor of New Mexico from 1995 to 2003 as a member of the Republican Party.

 He was also the Libertarian Party nominee for President of the United States in the 2012 and 2016 elections.
</item 14>

<item 15>
John Garabedian
John H. Garabedian is an American radio personality and disc jockey born on December 20, 1941 (age 75).

 He is best known as the creator and former long-time host of "Open House Party".

 He has been involved in Massachusetts radio and television stations for over fifty years.

 Garabedian currently owns three homes, all in New England: one in Southborough, Massachusetts, another on Cape Cod, and a cabin-like home in Cabot, Vermont.
</item 15>

<item 16>
Garcia Plays Dylan
Garcia Plays Dylan is an album composed of various live performances featuring Jerry Garcia playing covers of Bob Dylan songs.

 It is culled from performances from 1973–1995, and features Garcia playing with Grateful Dead, Legion of Mary, Jerry Garcia Band, and Garcia-Saunders.

 Garcia takes lead vocals on all tracks.
</item 16>

<item 17>
The Very Best of Jerry Garcia
The Very Best of Jerry Garcia is a compilation album with recordings by Jerry Garcia, Grateful Dead, Jerry Garcia Band, Old and in the Way, Jerry Garcia
Acoustic Band, and Reconstruction.

 It is meant to showcase Jerry's non-Grateful Dead work.
</item 17>

<item 18>
The J. Geils Band
The J. Geils Band was an American rock band formed in 1968, in Worcester, Massachusetts, under the leadership of guitarist John "J." Geils.

 The other band members included vocalist Peter Wolf, harmonica player Richard "Magic Dick" Salwitz, drummer Stephen Bladd, vocalist/keyboardist Seth Justman
and bassist Danny Klein.

 Wolf and Justman served as principal songwriters.

 The band played R&B-influenced blues rock during the 1970s and soon achieved commercial success before moving towards a more mainstream radio-friendly sound in
the early 1980s, which brought the band to its commercial peak.

 After Wolf left the band in 1983 to pursue a solo career, the band released one more album in 1984 with Justman on lead vocals before breaking up in 1985.

 Beginning in 1999, the band had several reunions prior to the death of its namesake founder J. Geils on April 11, 2017.
</item 18>

<item 19>
Cecil Gant
Cecil Gant (April 4, 1913 – February 4, 1951) was an American blues singer, songwriter and pianist, whose recordings of both ballads and "fiery piano rockers"
were successful in the mid- and late 1940s, and influenced the early development of rock and roll.

 His biggest hit was the 1944 ballad, "I Wonder".
</item 19>

<item 20>
On Broadway: Act One – October 28th, 1987
On Broadway: Act One – October 28th, 1987 is a three-CD live album by the Jerry Garcia Band and the Jerry Garcia Acoustic Band, two music groups led by Grateful
Dead guitarist and singer Jerry Garcia.

 It contains three complete sets of music, recorded at the Lunt-Fontanne Theatre in New York City on October 28, 1987.

 It was released by ATO Records on June 23, 2015.
</item 20>
=== END ITEM id=46561fcfd40184c6 ===

=== ITEM id=45e07e91fbd07f8c ===
Gold sentences and facts:
Sentence 0: Stone tools were made from a variety of stones . For example , flint and chert were shaped ( or chipped ) for use as cutting tools and weapons , while basalt and sandstone were used for ground stone tools , such as quern - stones . Wood , bone , shell , antler ( deer ) and other materials were widely used , as well . During the most recent part of the period , sediments ( such as clay ) were used to make pottery . Agriculture was developed and certain animals were domesticated as well .
  Fact 0.0: Stone tools were made from a variety of stones.
  Fact 0.1: Flint and chert were shaped, or chipped, for use as cutting tools and weapons.
  Fact 0.2: Basalt and sandstone were used for ground stone tools.
  Fact 0.3: Basalt and sandstone were used for ground stone tools such as quern-stones.
  Fact 0.4: Wood, bone, shell, and antler (deer) were widely used materials.
  Fact 0.5: Other materials were widely used as well.
  Fact 0.6: During the most recent part of the period, sediments such as clay were used to make pottery.
  Fact 0.7: Agriculture was developed.
  Fact 0.8: Certain animals were domesticated.

Retrieved items:
<item 1>
Stone Age
Stone Age artifacts include tools used by modern humans and by their predecessor species in the genus Homo , and possibly by the earlier partly contemporaneous
genera Australopithecus and Paranthropus . Bone tools were used during this period as well but are rarely preserved in the archaeological record . The Stone Age
is further subdivided by the types of stone tools in use . The Stone Age is the first of the three - age system of archaeology , which divides human
technological prehistory into three periods : The Stone Age The Bronze Age The Iron Age Contents ( hide ) 1 Historical significance 2 Stone Age in archaeology
2.1 Beginning of the Stone Age 2.2 End of the Stone Age 2.3 Concept of the Stone Age 2.4 Three - stage system 2.5 Problem of the transitions 3 Chronology 3.1
Three - age chronology 3.1. 1 Lower Paleolithic 3.1. 1.1 Oldowan in Africa 3.1. 1.2 Oldowan out of Africa 3.1. 1.3 Acheulean in Africa 3.1.
</item 1>

<item 2>
Stone Age
Stone Age - wikipedia Stone Age Jump to : navigation , search For other uses , see Stone Age ( disambiguation ) . Ġgantija temples in Gozo , Malta . Some of the
world 's oldest free - standing structures . The Stone Age ↑ before Homo ( Pliocene ) Paleolithic Lower Paleolithic Late Stone Age Homo Control of fire Stone
tools Middle Paleolithic Middle Stone Age Homo neanderthalensis Homo sapiens Recent African origin of modern humans Upper Paleolithic Late Stone Age Behavioral
modernity , Atlatl , Origin of the domestic dog Epipaleolithic Mesolithic Microliths , Bow , Canoe Natufian Khiamian Tahunian Heavy Neolithic Shepherd Neolithic
Trihedral Neolithic Pre-Pottery Neolithic Neolithic Neolithic Revolution , Domestication Pottery Neolithic Pottery ↓ Chalcolithic The Stone Age was a broad
prehistoric period during which stone was widely used to make implements with an edge , a point , or a percussion surface . The period lasted roughly 3.4
million years and ended between 8700 BCE and 2000 BCE with the advent of metalworking .
</item 2>

<item 3>
Stone Age
Some Oldowan tools are more carefully prepared to form a more regular edge . One distinguishing criterion is the size of the flakes . In contrast to the Oldowan
`` small flake '' tradition , Acheulean is `` large flake : '' `` The primary technological distinction remaining between Oldowan and the Acheulean is the
preference for large flakes ( > 10 cm ) as blanks for making large cutting tools ( handaxes and cleavers ) in the Acheulean . '' `` Large Cutting Tool ( LCT )
'' has become part of the standard terminology as well . In North Africa , the presence of Mode 2 remains a mystery , as the oldest finds are from Thomas Quarry
in Morocco at 0.9 mya . Archaeological attention , however , shifts to the Jordan Rift Valley , an extension of the East African Rift Valley ( the east bank of
the Jordan is slowly sliding northward as East Africa is thrust away from Africa ) . Evidence of use of the Nile Valley is in deficit , but Hominans could
easily have reached the palaeo - Jordan river from Ethiopia along the shores of the Red Sea , one side or the other .
</item 3>

<item 4>
Stone Age
This was the first Holocene extinction event . It possibly forced modification in the dietary habits of the humans of that age and with the emergence of
agricultural practices , plant - based foods also became a regular part of the diet . A number of factors have been suggested for the extinction : certainly
over-hunting , but also deforestation and climate change . The net effect was to fragment the vast ranges required by the large animals and extinguish them
piecemeal in each fragment . Shelter and habitat Around 2 million years ago , Homo habilis is believed to have constructed the first man - made structure in
East Africa , consisting of simple arrangements of stones to hold branches of trees in position . A similar stone circular arrangement believed to be around
380,000 years old was discovered at Terra Amata , near Nice , France . ( Concerns about the dating have been raised , see Terra Amata ) . Several human habitats
dating back to the Stone Age have been discovered around the globe , including : A tent - like structure inside a cave near the Grotte du Lazaret , Nice ,
France .
</item 4>

<item 5>
Stone Age
Due to the increased need to harvest and process plants , ground stone and polished stone artifacts became much more widespread , including tools for grinding ,
cutting , and chopping . Skara Brae located on Orkney island off Scotland is one of Europe 's best examples of a Neolithic village . The community contains
stone beds , shelves and even an indoor toilet linked to a stream . The first large - scale constructions were built , including settlement towers and walls ,
e.g. , Jericho and ceremonial sites , e.g. : Stonehenge . The Ġgantija temples of Gozo in the Maltese archipelago are the oldest surviving free standing
structures in the world , erected c. 3600 -- 2500 BCE . The earliest evidence for established trade exists in the Neolithic with newly settled people importing
exotic goods over distances of many hundreds of miles . These facts show that there were sufficient resources and co-operation to enable large groups to work on
these projects . To what extent this was a basis for the development of elites and social hierarchies is a matter of ongoing debate .
</item 5>

<item 6>
Stone Age
The Americas notably did not develop a widespread behavior of smelting Bronze or Iron after the Stone Age period , although the technology existed . Stone tool
manufacture continued even after the Stone Age ended in a given area . In Europe and North America , millstones were in use until well into the 20th century ,
and still are in many parts of the world . Concept of the Stone Age The terms `` Stone Age '' , `` Bronze Age '' , and `` Iron Age '' were never meant to
suggest that advancement and time periods in prehistory are only measured by the type of tool material , rather than , for example , social organization , food
sources exploited , adaptation to climate , adoption of agriculture , cooking , settlement and religion . Like pottery , the typology of the stone tools
combined with the relative sequence of the types in various regions provide a chronological framework for the evolution of man and society . They serve as
diagnostics of date , rather than characterizing the people or the society . Lithic analysis is a major and specialised form of archaeological investigation .
It involves the measurement of the stone tools to determine their typology , function and the technology involved .
</item 6>

<item 7>
Stone Age
It covers the greatest portion of humanity 's time ( roughly 99 % of `` human technological history '' , where `` human '' and `` humanity '' are interpreted to
mean the genus Homo ) , extending from 2.5 or 2.6 million years ago , with the first documented use of stone tools by hominans such as Homo habilis , to the end
of the Pleistocene around 10,000 BCE . The Paleolithic era ended with the Mesolithic , or in areas with an early neolithisation , the Epipaleolithic . Lower
Paleolithic Main article : Lower Paleolithic At sites dating from the Lower Paleolithic Period ( about 2,500,000 to 200,000 years ago ) , simple pebble tools
have been found in association with the remains of what may have been the earliest human ancestors . A somewhat more sophisticated Lower Paleolithic tradition ,
known as the Chopper chopping - tool industry , is widely distributed in the Eastern Hemisphere . This tradition is thought to have been the work of the hominin
species named Homo erectus . Although no such fossil tools have yet been found , it is believed that H. erectus probably made tools of wood and bone as well as
stone .
</item 7>

<item 8>
Stone Age
The 1981 film Quest for Fire by Jean - Jacques Annaud tells the story of a group of early homo sapiens searching for their lost fire . A 21st - century series ,
Chronicles of Ancient Darkness by Michelle Paver tells of two New Stone Age children fighting to fulfil a prophecy and save their clan . See also Homo Ice Age
Life timeline List of Stone Age art Megalith Nature timeline Pleistocene Prehistoric warfare Timeline of the Stone Age Notes ^ Jump up to :
https://web.archive.org/web/20100818123718/http://www.nhm.ac.uk/about-us/news/2010/august/oldest-tool-use-and-meat-eating-revealed75831.html Jump up ^ Ko ,
Kwang Hyun ( 2016 ) . `` Origins of human intelligence : The chain of tool - making and brain evolution '' ( PDF ) . Anthropological Notebooks. 22 ( 1 ) : 5 --
22 . Jump up ^ Barham & Mitchell 2008 , p. 106 Jump up ^ Barham & Mitchell 2008 , p.
</item 8>

<item 9>
Stone Age
Globally , societies were hunter - gatherers but evidence of regional identities begins to appear in the wide variety of stone tool types being developed to
suit very different environments . Epipaleolithic / Mesolithic Main articles : Epipaleolithic and Mesolithic The period starting from the end of the last ice
age , 10,000 years ago , to around 6,000 years ago was characterized by rising sea levels and a need to adapt to a changing environment and find new food
sources . The development of Mode 5 ( microlith ) tools began in response to these changes . They were derived from the previous Paleolithic tools , hence the
term Epipaleolithic , or were intermediate between the Paleolithic and the Neolithic , hence the term Mesolithic ( Middle Stone Age ) . The choice of a word
depends on exact circumstances and the inclination of the archaeologists excavating the site . Microliths were used in the manufacture of more efficient
composite tools , resulting in an intensification of hunting and fishing and with increasing social activity the development of more complex settlements , such
as Lepenski Vir . Domestication of the dog as a hunting companion probably dates to this period .
</item 9>

<item 10>
Stone Age
Mesolithic Neolithic Japanese Paleolithic Paleolithic Europe Middle Stone Age Later Stone Age Epipaleolithic Pre-Pottery Neolithic Pre-Pottery Neolithic A
Pre-Pottery Neolithic B Neolithic Revolution List of Neolithic cultures of China Nordic Stone Age Neolithic British Isles South Asian Stone Age Stone - Age
Poland Recent African origin of modern humans Bronze Age Chalcolithic Bronze Atlantic Bronze Age Nordic Bronze Age Bronze Age in Romania Bronze Age collapse
Iron Age History of ferrous metallurgy Iron meteorite Metallurgy British Iron Age Pre-Roman Iron Age Roman Iron Age Germanic Iron Age Iron Age Scandinavia Iron
Age India Iron Age China Tsebelda culture List of archaeological periods List of time periods ( hide ) Prehistoric technology Prehistory timeline outline Stone
Age subdivisions New Stone Age synoptic table Technology history Tools Farming Neolithic Revolution founder crops New World crops Ard / plough Celt Digging
stick Domestication Goad Irrigation Secondary products Sickle Terracing Food processing Fire Basket Cooking Earth oven Granaries Grinding slab Ground stone
Hearth Aşıklı Höyük Qesem Cave Manos Metate Mortar and pestle Pottery Quern - stone Storage pit Hunting Arrow Boomerang throwing stick Bow and arrow history
Nets Spear Spear -
</item 10>

<item 11>
Stone Age
The Neolithic was characterized primarily by herding societies rather than large agricultural societies , and although there was copper metallurgy in Africa as
well as bronze smelting , archaeologists do not currently recognize a separate Copper Age or Bronze Age . Moreover , the technologies included in those ' stages
' , as Goodwin called them , were not exactly the same . Since then , the original relative terms have become identified with the technologies of the
Paleolithic and Mesolithic , so that they are no longer relative . Moreover , there has been a tendency to drop the comparative degree in favor of the positive
: resulting in two sets of Early , Middle and Late Stone Ages of quite different content and chronologies . By voluntary agreement , archaeologists respect the
decisions of the Pan-African Congress of Prehistory , which meets every four years to resolve archaeological business brought before it . Delegates are actually
international ; the organization takes its name from the topic . Louis Leakey hosted the first one in Nairobi in 1947 . It adopted Goodwin and Lowe 's 3 - stage
system at that time , the stages to be called Early , Middle and Later .
</item 11>

<item 12>
Stone Age
Kiva Standing stones megalith row Stonehenge Pyramid Dwellings Neolithic architecture British megalith architecture Nordic megalith architecture Burdei Cave
Cliff dwelling Dugout Hut Quiggly hole Jacal Longhouse Mud brick Mehrgarh Neolithic long house Pit - house Pueblitos Pueblo Rock shelter Blombos Cave Abri de la
Madeleine Sibudu Cave Stone roof Roundhouse Stilt house Alp pile dwellings Wattle and daub Water management Check dam Cistern Flush toilet Reservoir Water well
Other architecture Archaeological features Broch Burnt mound fulacht fiadh Causewayed enclosure Tor enclosure Circular enclosure Goseck Cursus Henge
Thornborough Oldest buildings Megalithic architectural elements Midden Timber circle Timber trackway Sweet Track Arts and culture Material goods Baskets
Beadwork Beds Chalcolithic Clothing / textiles timeline Cosmetics Glue Hides shoes Ötzi Jewelry amber use Mirrors Pottery Cardium Grooved ware Linear Jōmon
Unstan ware Sewing needle Weaving Wine Winery wine press Prehist Art Art of the Upper Paleolithic Art of the Middle Paleolithic Blombos Cave List of Stone Age
art Bird stone Bradshaw rock paintings Cairn
</item 12>

<item 13>
Stone Age
- stone Storage pit Hunting Arrow Boomerang throwing stick Bow and arrow history Nets Spear Spear - thrower baton harpoon woomera Schöningen Spears Projectile
points Arrowhead Bare Island Cascade Clovis Cresswell Cumberland Eden Folsom Lamoka Manis Site Plano Transverse arrowhead Systems Game drive system Buffalo jump
Toolmaking Earliest toolmaking Oldowan Acheulean Mousterian Clovis culture Cupstone Fire hardening Gravettian culture Hafting Hand axe Grooves Langdale axe
industry Levallois technique Lithic core Lithic reduction analysis debitage flake Lithic technology Magdalenian culture Metallurgy Microblade technology Mining
Prepared - core technique Solutrean industry Striking platform Tool stone Uniface Yubetsu technique Other tools Adze Awl bone Axe Bannerstone Blade prismatic
Bone tool Bow drill Burin Canoe Oar Pesse canoe Chopper tool Cleaver Denticulate tool Fire plough Fire - saw Hammerstone Knife Microlith Quern - stone Racloir
Rope Scraper side Stone tool Tally stick Weapons Wheel illustration Architecture Ceremonial Göbekli Tepe Kiva Standing stones megalith row Stonehenge Pyramid
Dwellings Neolithic architecture British
</item 13>

<item 14>
Stone Age
Although some late Neolithic societies formed complex stratified chiefdoms similar to Polynesian societies such as the Ancient Hawaiians , based on the
societies of modern tribesmen at an equivalent technological level , most Neolithic societies were relatively simple and egalitarian . A comparison of art in
the two ages leads some theorists to conclude that Neolithic cultures were noticeably more hierarchical than the Paleolithic cultures that preceded them . Three
- stage chronology The earlier or early Stone Age ( esa ) Main articles : Paleolithic and Lower Paleolithic Acheulean biface from Lake Langano area , Ethiopia .
This period is not to be identified with `` Old Stone Age '' , a translation of Paleolithic , or with Paleolithic , or with the `` Earlier Stone Age '' that
originally meant what became the Paleolithic and Mesolithic . In the initial decades of its definition by the Pan-African Congress of Prehistory , it was
parallel in Africa to the Upper and Middle Paleolithic . However , since then Radiocarbon dating has shown that the Middle Stone Age is in fact contemporaneous
with the Middle Paleolithic .
</item 14>

<item 15>
Stone Age
There is additional evidence that Oldowan , or Mode 1 , tools were utilized in `` percussion technology '' ; that is , they were designed to be gripped at the
blunt end and strike something with the edge , from which use they were given the name of choppers . Modern science has been able to detect mammalian blood
cells on Mode 1 tools at Sterkfontein , Member 5 East , in South Africa . As the blood must have come from a fresh kill , the tool users are likely to have done
the killing and used the tools for butchering . Plant residues bonded to the silicon of some tools confirm the use to chop plants . Although the exact species
authoring the tools remains unknown , Mode 1 tools in Africa were manufactured and used predominantly by Homo habilis . They can not be said to have developed
these tools or to have contributed the tradition to technology . They continued a tradition of yet unknown origin . As chimpanzees sometimes naturally use
percussion to extract or prepare food in the wild , and may use either unmodified stones or stones that they have split , creating an Oldowan tool , the
tradition may well be far older than its current record .
</item 15>

<item 16>
Stone Age
The key anatomical and behavioral features required for tool manufacture , which are possessed only by Hominans , are the larger thumb and the ability to hold
by means of an assortment of grips . Food and drink Main articles : Paleolithic diet and Paleolithic diet and nutrition Food sources of the Palaeolithic hunter
- gatherers were wild plants and animals harvested from the environment . They liked animal organ meats , including the livers , kidneys and brains . Large
seeded legumes were part of the human diet long before the agricultural revolution , as is evident from archaeobotanical finds from the Mousterian layers of
Kebara Cave , in Israel . Moreover , recent evidence indicates that humans processed and consumed wild cereal grains as far back as 23,000 years ago in the
Upper Paleolithic . Near the end of the Wisconsin glaciation , 15,000 to 9,000 years ago , mass extinction of Megafauna such as the Wooly mammoth occurred in
Asia , Europe , North America and Australia . This was the first Holocene extinction event .
</item 16>

<item 17>
Stone Age
Schick , Kathy D. ; Toth , Nicholas ( 1993 ) . Making Silent Stones Speak : Human Evolution and the Dawn of Technology . New York : Simon & Schuster . ISBN 0 -
671 - 69371 - 9 . Shea , John J. ( 2010 ) . `` Stone Age Visiting Cards Revisited : a Strategic Perspective on the Lithic Technology of Early Hominin Dispersal
'' . In Fleagle , John G. ; Shea , John J. ; Grine , Frederick E. ; Boden , Andrea L. ; Leakey , Richard E , . Out of Africa I : the First Hominin Colonization
of Eurasia . Dordrecht ; Heidelberg ; London ; New York : Springer . pp. 47 -- 64 . Further reading Scarre , Christopher ( ed . ) ( 1988 ) . Past Worlds : The
Times Atlas of Archaeology . London : Times Books . ISBN 0 - 7230 - 0306 - 8 . CS1 maint : Extra text : authors list ( link ) External links Wikimedia Commons
has media related to Stone Age .
</item 17>

<item 18>
Stone Age
The species who made the Pliocene tools remains unknown . Fragments of Australopithecus garhi , Australopithecus aethiopicus and Homo , possibly Homo habilis ,
have been found in sites near the age of the Gona tools . End of the Stone Age Innovation of the technique of smelting ore ended the Stone Age and began the
Bronze Age . The first most significant metal manufactured was bronze , an alloy of copper and tin , each of which was smelted separately . The transition from
the Stone Age to the Bronze Age was a period during which modern people could smelt copper , but did not yet manufacture bronze , a time known as the Copper Age
, or more technically the Chalcolithic , `` copper - stone '' age . The Chalcolithic by convention is the initial period of the Bronze Age . The Bronze Age was
followed by the Iron Age . The transition out of the Stone Age occurred between 6000 BCE and 2500 BCE for much of humanity living in North Africa and Eurasia .
</item 18>

<item 19>
Stone Age
Starting in the grasslands of the rift , Homo erectus , the predecessor of modern humans , found an ecological niche as a tool - maker and developed a
dependence on it , becoming a `` tool equipped savanna dweller . '' Stone Age in archaeology Beginning of the Stone Age Obsidian projectile point The oldest
indirect evidence found of stone tool use is fossilised animal bones with tool marks ; these are 3.4 million years old and were found in the Lower Awash Valley
in Ethiopia . Archaeological discoveries in Kenya in 2015 , identifying possibly the oldest known evidence of hominin use of tools to date , have indicated that
Kenyanthropus platyops ( a 3.2 to 3.5 - million - year - old Pliocene hominin fossil discovered in Lake Turkana , Kenya in 1999 ) may have been the earliest
tool - users known . The oldest stone tools were excavated from the site of Lomekwi 3 in West Turkana , northwestern Kenya , and date to 3.3 million years old .
</item 19>

<item 20>
Stone Age
Its beginnings are roughly contemporaneous with the European Upper Paleolithic . It lasts until historical times and this includes cultures corresponding to
Mesolithic and Neolithic in other regions . Material culture Tools Stone tools were made from a variety of stones . For example , flint and chert were shaped (
or chipped ) for use as cutting tools and weapons , while basalt and sandstone were used for ground stone tools , such as quern - stones . Wood , bone , shell ,
antler ( deer ) and other materials were widely used , as well . During the most recent part of the period , sediments ( such as clay ) were used to make
pottery . Agriculture was developed and certain animals were domesticated as well . Some species of non-primates are able to use stone tools , such as the sea
otter , which breaks abalone shells with them . Primates can both use and manufacture stone tools . This combination of abilities is more marked in apes and men
, but only men , or more generally Hominans , depend on tool use for survival .
</item 20>
=== END ITEM id=45e07e91fbd07f8c ===
