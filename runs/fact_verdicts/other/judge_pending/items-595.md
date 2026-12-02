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

=== ITEM id=4b1f76cb42650ba0 ===
Gold sentences and facts:
Sentence 0: In graph theory , a loop ( also called a self - loop or a `` buckle '' ) is an edge that connects a vertex to itself . A simple graph contains no loops .
  Fact 0.0: In graph theory, a loop is an edge that connects a vertex to itself
  Fact 0.1: A loop is also called a self-loop
  Fact 0.2: A loop is also called a buckle
  Fact 0.3: A simple graph contains no loops

Retrieved items:
<item 1>
Vanishing point
She notes , in terms of projective geometry , the vanishing point is the image of the point at infinity associated with L , as the sightline from O through the
vanishing point is parallel to L . Vanishing line ( edit ) As a vanishing point originates in a line , so a vanishing line originates in a plane α that is not
parallel to the picture π . Given the eye point O , and β the plane parallel to α and lying on O , then the vanishing line of α is β ∩ π . For example , when α
is the ground plane and β is the horizon plane , then the vanishing line of α is the horizon line β ∩ π . Anderson notes , `` Only one particular vanishing line
occurs , often referred to as the `` horizon '' . To put it simply , the vanishing line of some plane , say α , is obtained by the intersection of the image
plane with another plane , say β , parallel to the plane of interest ( α ) , passing through the camera center . For different sets of lines parallel to this
plane α , their respective vanishing points will lie on this vanishing line .
</item 1>

<item 2>
Vanishing point
The horizon line is a theoretical line that represents the eye level of the observer . If the object is below the horizon line , its vanishing lines angle up to
the horizon line . If the object is above , they slope down . All vanishing lines end at the horizon line . Properties of vanishing points ( edit ) 1 .
Projections of two sets of parallel lines lying in some plane π appear to converge , i.e. the vanishing point associated with that pair , on a horizon line , or
vanishing line H formed by the intersection of the image plane with the plane parallel to π and passing through the pinhole . Proof : Consider the ground plane
π , as y = c which is , for the sake of simplicity , orthogonal to the image plane . Also , consider a line L that lies in the plane π , which is defined by the
equation ax + bz = d .
</item 2>

<item 3>
A graph-theory loop (self-loop or buckle) connects a vertex to itself. Simple graphs exclude loops; conventions distinguish graphs, multigraphs, and
pseudographs. A loop contributes two to an undirected vertex’s degree, or one to both in-degree and out-degree in a directed graph. A one-vertex graph whose
edges are all loops is a bouquet.

In perspective drawing, parallel 3D lines appear to meet at vanishing points: one-, two-, or three-point perspective reflects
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
Vanishing point
This is one - point perspective . Similarly , when the image plane intersects two world - coordinate axes , lines parallel to those planes will meet at infinity
and form two vanishing points . This is called two - point perspective . In three - point perspective the image plane intersects the x , y , and z axes and
therefore lines parallel to these axes intersect , resulting in three different vanishing points . See also : Property 1 below Theorem ( edit ) The vanishing
point theorem is the principal theorem in the science of perspective . It says that the image in a picture plane π of a line L in space , not parallel to the
picture , is determined by its intersection with π and its vanishing point . Some authors have used the phrase , `` the image of a line includes its vanishing
point '' . Guidobaldo del Monte gave several verifications , and Humphry Ditton called the result the `` main and Great Proposition '' . Brook Taylor wrote the
first book in English on perspective in 1714 , which introduced the term `` vanishing point '' and was the first to fully explain the geometry of multipoint
perspective , and historian Kirsti Andersen compiled these observations .
</item 5>

<item 6>
Vanishing point
A line segment on the image corresponds to a great circle on this sphere , and the vanishing point in the image is mapped to a point . The Gaussian sphere has
accumulator cells that increase when a great circle passes through them , i.e. in the image a line segment intersects the vanishing point . Several
modifications have been made since , but one of the most efficient techniques was using the Hough Transform , mapping the parameters of the line segment to the
bounded space . Cascaded Hough Transforms have been applied for multiple vanishing points . The process of mapping from the image to the bounded spaces causes
the loss of the actual distances between line segments and points . In the search step , the accumulator cell with the maximum number of line segments passing
through it is found . This is followed by removal of those line segments , and the search step is repeated until this count goes below a certain threshold . As
more computing power is now available , points corresponding to two or three mutually orthogonal directions can be found . Applications of vanishing points (
edit ) Use of cross-ratios in projective geometry to measure real - world dimensions of features depicted in a perspective projection .
</item 6>

<item 7>
Drawing
Typically this convergence point is somewhere along the horizon , as buildings are built level with the flat surface . When multiple structures are aligned with
each other , such as buildings along a street , the horizontal tops and bottoms of the structures typically converge at a vanishing point . When both the fronts
and sides of a building are drawn , then the parallel lines forming a side converge at a second point along the horizon ( which may be off the drawing paper . )
This is a two - point perspective . Converging the vertical lines to a third point above or below the horizon then produces a three - point perspective . Depth
can also be portrayed by several techniques in addition to the perspective approach above . Objects of similar size should appear ever smaller the further they
are from the viewer . Thus the back wheel of a cart appears slightly smaller than the front wheel . Depth can be portrayed through the use of texture . As the
texture of an object gets further away it becomes more compressed and busy , taking on an entirely different character than if it was close . Depth can also be
portrayed by reducing the contrast in more distant objects , and by making their colors less saturated .
</item 7>

<item 8>
Drawing
A similar effect can be achieved by drawing different tones close together . A light edge next to a dark background stands out to the eye , and almost appears
to float above the surface . Form and Proportion ( edit ) Proportions of the human body Measuring the dimensions of a subject while blocking in the drawing is
an important step in producing a realistic rendition of the subject . Tools such as a compass can be used to measure the angles of different sides . These
angles can be reproduced on the drawing surface and then rechecked to make sure they are accurate . Another form of measurement is to compare the relative sizes
of different parts of the subject with each other . A finger placed at a point along the drawing implement can be used to compare that dimension with other
parts of the image . A ruler can be used both as a straightedge and a device to compute proportions . Variation of proportion with age When attempting to draw a
complicated shape such as a human figure , it is helpful at first to represent the form with a set of primitive volumes . Almost any form can be represented by
some combination of the cube , sphere , cylinder , and cone .
</item 8>

<item 9>
Vanishing point
say D , will have the same vanishing point or converge at the same vanishing points . Mathematically , let q ≡ ( x , y , f ) be a point lying on the image plane
, where f is the focal length ( of the camera associated with the image ) , and let v ≡ ( x / h , y / h , f / h ) be the unit vector associated with q , where h
= √ x + y + f . If we consider a straight line in space S with the unit vector n ≡ ( n , n , n ) and its vanishing point v , the unit vector associated with v
is equal to n , assuming both are assumed to point towards the image plane . When the image plane is parallel to two world - coordinate axes , lines parallel to
the axis which is cut by this image plane will meet at infinity i.e. at the vanishing point . Lines parallel to the other two axes will not form vanishing
points as they are parallel to the image plane . This is one - point perspective .
</item 9>

<item 10>
Further separation of the eye’s forward layer can create aqueous humour, boosting refraction and circulation. A nontransparent ring around the lens can support
more blood vessels and larger eyes while masking lens-edge imperfections—a need that grows with lens curvature, power, eye size, resolution, aperture, and
survival demands. This design is functionally like most vertebrate eyes; vertebrate eyes share a basic pattern. Vertebrates have five classes of visual opsins.
</item 10>

<item 11>
Vanishing point
If we know the coordinates of one of these points , say v , and the direction of a straight line on the image plane , which passes through a second point , say
v , we can compute the coordinates of both v and v 3 . Let A , B , and C be three mutually orthogonal straight lines in space and v ≡ ( x , y , f ) , v ≡ ( x ,
y , f ) , v ≡ ( x , y , f ) be the three corresponding vanishing points respectively . The orthocenter of the triangle with vertices in the three vanishing
points is the intersection of the optical axis and the image plane . Curvilinear and reverse perspective ( edit ) A curvilinear perspective is a drawing with
either 4 or 5 vanishing points . In 5 - point perspective the vanishing points are mapped into a circle with 4 vanishing points at the cardinal headings N , W ,
S , E and one at the circle 's origin . A reverse perspective is a drawing with vanishing points that are placed outside the painting with the illusion that
they are `` in front of '' the painting . Single point perspective projection . Double point perspective projection .
</item 11>

<item 12>
Typeface anatomy
ij each have a dot , jot , or tittle . Angles of strokes are called apices if at the top and vertices if at the bottom . w has one apex and two vertices ; v has
one vertex . The font shown in the example is stressed : strokes have varying widths . In this example , the stroke at the top of the g is thinner at the top
and bottom than on the sides -- a vertical stress . Terminals ( edit ) The terminals ( ends ) of instrokes and outstrokes often end in serif or sans - serif . A
seriffed terminal may be described as a wedge , bulbous , teardrop , slab , etc. , depending on the design of the type . Sorting typefaces can be practical
based on its look . A clue feature is to define the serif style . Some designs also have spurs , which are smaller than serifs and appear on angles rather than
at a terminal , as on e or G . Space ( edit ) Areas of negative space ( white space ) formed by straight or curved strokes are called counters . Closed counters
are found in abdegopq ABDOPQR , and open counters in acefhmnrstu .
</item 12>

<item 13>
Vanishing point
Vanishing point - wikipedia Vanishing point Jump to : navigation , search For other uses , see Vanishing point ( disambiguation ) . A vanishing point can be
seen at the far end of this railroad . A vanishing point is a point on the image plane of a perspective drawing where the two - dimensional perspective
projections ( or drawings ) of mutually parallel lines in three - dimensional space appear to converge . When the set of parallel lines is perpendicular to a
picture plane , the construction is known as one - point perspective , and their vanishing point corresponds to the oculus , or `` eye point '' , from which the
image should be viewed for correct perspective geometry . Traditional linear drawings use objects with one to three sets of parallels , defining one to three
vanishing points . Part of a series on Graphical projection Planar ( show ) Parallel projection Orthographic projection Multiview projection Axonometric
projection Isometric projection Oblique projection Perspective projection Curvilinear perspective Reverse perspective Views ( show ) 2.
</item 13>

<item 14>
Vanishing point
A , B , C , D and V are points on the image , their separation given in pixels ; A ' , B ' , C ' and D ' are in the real world , their separation in metres . In
( 1 ) , the width of the side street , W is computed from the known widths of the adjacent shops . In ( 2 ) , the width of only one shop is needed because a
vanishing point , V is visible . Camera calibration : The vanishing points of an image contain important information for camera calibration . Various
calibration techniques have been introduced using the properties of vanishing points to find intrinsic and extrinsic calibration parameters . 3D reconstruction
: A man - made environment has two main characteristics -- several lines in the scene are parallel , and a number of edges present are orthogonal . Vanishing
points aid in comprehending the environment . Using sets of parallel lines in the plane , the orientation of the plane can be calculated using vanishing points
. Torre and Coelho performed extensive investigation in the use of vanishing points to implement a full system .
</item 14>

<item 15>
Using contrasting tones—especially a light edge against a dark background—can make forms appear to stand out or float. Realistic drawing depends on measuring
angles and comparing the relative sizes of parts, using tools such as a compass, finger, or ruler to check accuracy. Complex forms, including the human figure,
can be blocked in as combinations of basic volumes: cubes, spheres, cylinders, and cones. Body proportions vary with age.
</item 15>

<item 16>
Loop (graph theory)
Such a graph is called a bouquet . Contents ( hide ) 1 Degree 2 See also 3 References 4 External links Degree ( edit ) For an undirected graph , the degree of a
vertex is equal to the number of adjacent vertices . A special case is a loop , which adds two to the degree . This can be understood by letting each connection
of the loop edge count as its own adjacent vertex . In other words , a vertex with a loop `` sees '' itself as an adjacent vertex from both ends of the edge
thus adding two , not one , to the degree . For a directed graph , a loop adds one to the in degree and one to the out degree . See also ( edit ) Loops in Graph
Theory Cycle ( graph theory ) Graph theory Glossary of graph theory Loops in Topology Möbius ladder Möbius strip Strange loop Klein bottle References ( edit )
Balakrishnan , V.K. ; Graph Theory , McGraw - Hill ; 1 edition ( February 1 , 1997 ) . ISBN 0 - 07 - 005489 - 4 .
</item 16>

<item 17>
Vanishing point
Using perspective pinhole projections , a point on L projected on the image plane will have coordinates defined as , x ′ = f x / z = f d − bz / az y ′ = f y / z
= f c / z This is the parametric representation of the image L ′ of the line L with z as the parameter . When z → − ∞ it stops at the point ( x ′ , y ′ ) = ( −
fb / a , 0 ) on the x ′ axis of the image plane . This is the vanishing point corresponding to all parallel lines with slope − b / a in the plane π . All
vanishing points associated with different lines with different slopes belonging to plane π will lie on the x ′ axis , which in this case is the horizon line .
2 . Let A , B , and C be three mutually orthogonal straight lines in space and v ≡ ( x , y , f ) , v ≡ ( x , y , f ) , v ≡ ( x , y , f ) be the three
corresponding vanishing points respectively .
</item 17>

<item 18>
Typeface anatomy
The close counter in e is also named eye . Angles of white space , as in w , are corners ( w has three corners ) ; the term is not used for angles of strokes .
The small corner formed by a serif , whether curved or angular , is called the serif bracket . Proportions ( edit ) A subtle change in proportion impacts weight
, perception , measure , and legibility . The letterform height compared to its stroke width modifies the aspect ; this slight change in weight sometimes helps
to create emphasis . The disparity between thick and thin strokes , known as stress , alters optical perception . As an example , the initial san serif
typefaces used a constantly thin stroke . The technological advances allow drawing thinner strokes . Condense type occupies less space than expanded type , then
the text written on a page can be reduced to half a page. The capline and x-height ratio improve or decrease word legibility . Metal type era ( edit ) During
the late metal type period , many fonts ( particularly in American typefounding ) were issued to `` common line '' . This meant that they were made to
standardised proportions , so that fonts of different typefaces could be mixed with no difficulty .
</item 18>

<item 19>
Loop (graph theory)
Loop ( graph Theory ) - wikipedia Loop ( graph Theory ) Jump to : navigation , search A graph with a loop on vertex 1 In graph theory , a loop ( also called a
self - loop or a `` buckle '' ) is an edge that connects a vertex to itself . A simple graph contains no loops . Depending on the context , a graph or a
multigraph may be defined so as to either allow or disallow the presence of loops ( often in concert with allowing or disallowing multiple edges between the
same vertices ) : Where graphs are defined so as to allow loops and multiple edges , a graph without loops or multiple edges is often distinguished from other
graphs by calling it a `` simple graph '' . Where graphs are defined so as to disallow loops and multiple edges , a graph that does have loops or multiple edges
is often distinguished from the graphs that satisfy these constraints by calling it a `` multigraph '' or `` pseudograph '' . In a graph with one vertex , all
edges must be loops . Such a graph is called a bouquet .
</item 19>

<item 20>
Vanishing point
5 D Bird 's - eye view Cross section Cutaway drawing Exploded view drawing Fisheye lens Panorama Worm 's - eye view Zoom lens Topics ( show ) 3D projection
Anamorphosis Axonometry Computer graphics Computer - aided design Descriptive geometry Engineering drawing Map projection Picture plane Plans ( drawings )
Projection ( linear algebra ) Projection plane Projective geometry Stereoscopy Technical drawing Vanishing point Video game graphics Viewing frustum Contents (
hide ) 1 Vector notation 2 Theorem 3 Vanishing line 4 Properties of vanishing points 5 Curvilinear and reverse perspective 6 Detection of vanishing points 7
Applications of vanishing points 8 See also 9 References 10 External links Vector notation ( edit ) A 2D construction of perspective viewing , showing the
formation of a vanishing point The vanishing point may also be referred to as the `` direction point '' , as lines having the same directional vector , say D ,
will have the same vanishing point or converge at the same vanishing points .
</item 20>
=== END ITEM id=4b1f76cb42650ba0 ===

=== ITEM id=266f533e9b05466b ===
Gold sentences and facts:
Sentence 0: Cuban War of Independence An estimated 200,000 Cubans died in Spanish concentration camps . Date February 24 , 1895 -- February 15 , 1898 ( 2 years , 11 months , 3 weeks and 1 day ) Location Cuba ( Caribbean ) Result Cuban victory American Intervention ; Expulsion of the Spanish colonial government during Spanish -- American War ( 1898 ) . Treaty of Paris United States Military Government in Cuba Cuban independence Belligerents Spain Spanish Cuba Spanish Philippines Cuban nationalists United States Commanders and leaders Arsenio Linares Manuel Macías Ramón Blanco Valeriano Weyler Patricio Montojo Pascual Cervera Máximo Gómez Calixto García José Martí † Antonio Maceo † Nelson A. Miles William Shafter George Dewey William T. Sampson Strength 196,000 53,774 rebels 28,000 -- 60,000 US regulars and 200,000 + volunteers Casualties and losses 786 killed in action 8,627 DOW 53,313 dead from disease 900 killed in action ( 1898 ) 5,180 Cuban insurgents died in combat 3,437 Cuban insurgents dead from disease 385 US soldiers died in combat 2,061 US soldiers dead from disease 300,000 total Cubans dead ( most of them civilian fatalities in the concentration camps )
  Fact 0.0: An estimated 200,000 Cubans died in Spanish concentration camps.
  Fact 0.1: The Cuban War of Independence started on February 24, 1895.
  Fact 0.2: The Cuban War of Independence ended on February 15, 1898.
  Fact 0.3: The Cuban War of Independence lasted 2 years, 11 months, 3 weeks and 1 day.
  Fact 0.4: The Cuban War of Independence took place in Cuba in the Caribbean.
  Fact 0.5: The result of the Cuban War of Independence was a Cuban victory.
  Fact 0.6: The result of the Cuban War of Independence included American intervention.
  Fact 0.7: The result of the Cuban War of Independence included the expulsion of the Spanish colonial government.
  Fact 0.8: The expulsion of the Spanish colonial government happened during the Spanish-American War (1898).
  Fact 0.9: The Treaty of Paris is listed as a result.
  Fact 0.10: The United States Military Government in Cuba is listed as a result.
  Fact 0.11: Cuban independence is listed as a result.
  Fact 0.12: The belligerents were Spain, Spanish Cuba, Spanish Philippines, Cuban nationalists and the United States.
  Fact 0.13: The commanders and leaders listed include Arsenio Linares, Manuel Macias, Ramon Blanco, Valeriano Weyler, Patricio Montojo and Pascual Cervera.
  Fact 0.14: The commanders and leaders listed include Maximo Gomez, Calixto Garcia, Jose Marti (died) and Antonio Maceo (died).
  Fact 0.15: The commanders and leaders listed include Nelson A. Miles, William Shafter, George Dewey and William T. Sampson.
  Fact 0.16: The strength figures include 196,000 and 53,774 rebels.
  Fact 0.17: The strength figures include 28,000 to 60,000 US regulars.
  Fact 0.18: The strength figures include 200,000 or more volunteers.
  Fact 0.19: 786 were killed in action.
  Fact 0.20: 8,627 died of wounds.
  Fact 0.21: 53,313 died from disease.
  Fact 0.22: 900 were killed in action in 1898.
  Fact 0.23: 5,180 Cuban insurgents died in combat.
  Fact 0.24: 3,437 Cuban insurgents died from disease.
  Fact 0.25: 385 US soldiers died in combat.
  Fact 0.26: 2,061 US soldiers died from disease.
  Fact 0.27: The total of Cubans dead was 300,000.
  Fact 0.28: Most of the 300,000 Cubans dead were civilian fatalities in the concentration camps.
Sentence 1: Martí was killed shortly after landing on May 19 , 1895 , at Dos Rios , but Máximo Gomez and Antonio Maceo fought on , taking the war to all parts of Oriente . By the end of June , all of Camagüey was at war . Based on new research in Cuban sources , historian John Lawrence Tone demonstrated that Gomez and Maceo were the first to force the civilian forces to choose sides . `` Either they relocated to the east side of the islands , where the Cubans controlled the mountainous terrain , or they would be accused of supporting the Spanish and be subject to immediate trial and execution . '' Continuing west , they were joined by 1868 war veterans , such as Polish internationalist General Carlos Roloff and Serafín Sánchez in Las Villas , who brought weapons , men and experience to the revolutionaries ' arsenal .
  Fact 1.0: Jose Marti was killed shortly after landing on May 19, 1895.
  Fact 1.1: Jose Marti was killed at Dos Rios.
  Fact 1.2: Maximo Gomez fought on after Marti was killed.
  Fact 1.3: Antonio Maceo fought on after Marti was killed.
  Fact 1.4: Gomez and Maceo took the war to all parts of Oriente.
  Fact 1.5: By the end of June, all of Camaguey was at war.
  Fact 1.6: Historian John Lawrence Tone demonstrated, based on new research in Cuban sources, that Gomez and Maceo were the first to force the civilian forces to choose sides.
  Fact 1.7: Civilians had to relocate to the east side of the islands, where the Cubans controlled the mountainous terrain, or be accused of supporting the Spanish.
  Fact 1.8: Civilians who were accused of supporting the Spanish would be subject to immediate trial and execution.
  Fact 1.9: Gomez and Maceo continued west.
  Fact 1.10: Gomez and Maceo were joined by 1868 war veterans.
  Fact 1.11: Polish internationalist General Carlos Roloff was one of the 1868 war veterans who joined them.
  Fact 1.12: Serafin Sanchez was one of the 1868 war veterans who joined them in Las Villas.
  Fact 1.13: The 1868 war veterans brought weapons, men and experience to the revolutionaries' arsenal.
Sentence 2: During the years 1869 -- 1888 of the so - called `` Rewarding Truce '' , lasting for 17 years from the end of the Ten Years ' War in 1878 , there were fundamental social changes in Cuban society . With the abolition of slavery in October 1886 , freedmen joined the ranks of farmers and the urban working class . The economy could no longer sustain itself with the shift and changes ; therefore , many wealthy Cubans lost their property , and joined the urban middle class . The number of sugar mills dropped and efficiency increased : only companies , and the most powerful plantation owners , remained in business followed by the Central Board of Artisans in 1879 , and many more across the island . After his second deportation to Spain in 1878 , José Martí moved to the United States in 1881 . There he mobilized the support of the Cuban exile community , especially in Ybor City ( Tampa area ) and Key West , Florida . His goal was revolution in order to achieve independence from Spain . Martí lobbied against the U.S. annexation of Cuba , which was desired by some politicians in both the U.S. and Cuba .
  Fact 2.0: During the years 1869 to 1888, the so-called Rewarding Truce took place.
  Fact 2.1: The Rewarding Truce lasted 17 years.
  Fact 2.2: The Rewarding Truce lasted from the end of the Ten Years' War in 1878.
  Fact 2.3: There were fundamental social changes in Cuban society during the Rewarding Truce.
  Fact 2.4: Slavery was abolished in October 1886.
  Fact 2.5: Freedmen joined the ranks of farmers and the urban working class after the abolition of slavery.
  Fact 2.6: The Cuban economy could no longer sustain itself with the shift and changes.
  Fact 2.7: Many wealthy Cubans lost their property.
  Fact 2.8: Many wealthy Cubans joined the urban middle class.
  Fact 2.9: The number of sugar mills dropped and efficiency increased.
  Fact 2.10: Only companies and the most powerful plantation owners remained in business.
  Fact 2.11: The Central Board of Artisans was formed in 1879.
  Fact 2.12: Many more such groups followed across the island.
  Fact 2.13: Jose Marti was deported to Spain a second time in 1878.
  Fact 2.14: Jose Marti moved to the United States in 1881.
  Fact 2.15: In the United States, Marti mobilized support from the Cuban exile community.
  Fact 2.16: Marti mobilized support especially in Ybor City (Tampa area) and Key West, Florida.
  Fact 2.17: Marti's goal was revolution to achieve independence from Spain.
  Fact 2.18: Marti lobbied against the U.S. annexation of Cuba.
  Fact 2.19: Some politicians in both the U.S. and Cuba desired the U.S. annexation of Cuba.

Retrieved items:
<item 1>
Cuban War of Independence
Cuban war of independence - wikipedia Cuban war of independence Jump to : navigation , search The neutrality of this article is disputed . Relevant discussion
may be found on the talk page . Please do not remove this message until conditions to do so are met . ( March 2014 ) ( Learn how and when to remove this
template message ) Cuban War of Independence An estimated 200,000 Cubans died in Spanish concentration camps . Date February 24 , 1895 -- February 15 , 1898 ( 2
years , 11 months , 3 weeks and 1 day ) Location Cuba ( Caribbean ) Result Cuban victory American Intervention ; Expulsion of the Spanish colonial government
during Spanish -- American War ( 1898 ) . Treaty of Paris United States Military Government in Cuba Cuban independence Belligerents Spain Spanish Cuba Spanish
Philippines Cuban nationalists United States Commanders and leaders Arsenio Linares Manuel Macías Ramón Blanco Valeriano Weyler Patricio Montojo Pascual Cervera
Máximo Gómez Calixto García José Martí † Antonio Maceo † Nelson A. Miles William Shafter George Dewey William T.
</item 1>

<item 2>
Cuban War of Independence
Such coverage continued after Spain had replaced Weyler and changed its policies . American public opinion was very much in favor of intervening on behalf of
the Cubans . In January 1898 , a riot by Cuban Spanish loyalists against the new autonomous government broke out in Havana . They destroyed the printing presses
of four local newspapers that had published articles critical of Spanish Army atrocities . The U.S. Consul - General cabled Washington with fears for the lives
of Americans living in Havana . In response , the battleship USS Maine was sent to Havana in the last week of January . On February 15 , 1898 , the Maine was
rocked by an explosion , killing 258 of the crew and sinking the ship in the harbor . At the time , a military Board of Investigations decided that the Maine
had exploded due to the detonation of a mine underneath the hull . However , later investigations decided that it was likely something inside the ship , though
the cause of the explosion has not been clearly established to this day .
</item 2>

<item 3>
Cuban War of Independence
When Cuba 's first war of independence broke out in 1868 , some of those same soldiers were assigned to Cuba ; they brought along what by then become a
derogatory Spanish slur for insurgents . The Cubans adopted the name with pride . After the Ten Years ' War , the government had forbidden possession of weapons
by private individuals . From the beginning of the uprising , the rebels were hampered by the lack of suitable weapons . They compensated by using guerrilla -
style fighting , based on quick raids and fades to the environment , the element of surprise , mounting their forces on fast horses , and using machetes against
regular troops on the march . They acquired most of their weapons and ammunition in raids on the Spaniards . Between June 11 , 1895 , and November 30 , 1897 ,
out of sixty attempts to bring weapons and supplies to the rebels from outside the country , only one succeeded through the protection of the British . Twenty -
eight ships were intercepted within U.S. territory ; five were intercepted at sea by the U.S.
</item 3>

<item 4>
Cuban War of Independence
Contents ( hide ) 1 Background 2 War 3 The Maine incident 4 The Spanish -- American War 5 Peace 6 Analysis 7 See also 8 References 9 Further reading Background
During the years 1869 -- 1888 of the so - called `` Rewarding Truce '' , lasting for 17 years from the end of the Ten Years ' War in 1878 , there were
fundamental social changes in Cuban society . With the abolition of slavery in October 1886 , freedmen joined the ranks of farmers and the urban working class .
The economy could no longer sustain itself with the shift and changes ; therefore , many wealthy Cubans lost their property , and joined the urban middle class
. The number of sugar mills dropped and efficiency increased : only companies , and the most powerful plantation owners , remained in business followed by the
Central Board of Artisans in 1879 , and many more across the island . After his second deportation to Spain in 1878 , José Martí moved to the United States in
1881 . There he mobilized the support of the Cuban exile community , especially in Ybor City ( Tampa area ) and Key West , Florida .
</item 4>

<item 5>
Cuban War of Independence
In mid-September , representatives of the five Liberation Army Corps assembled in Jimaguayú , Camagüey to approve the `` Jimaguayú Constitution . '' They
established a central government , which grouped the executive and legislative powers into one entity named `` Government Council '' , headed by Salvador
Cisneros and Bartolomé Masó . After some time of consolidation in the three eastern provinces , the liberation armies headed for Camagüey and then Matanzas ,
outmaneuvering and deceiving the Spanish Army several times . They defeated Spanish Gen. Arsenio Martínez - Campos y Antón , who had gained victory in the Ten -
Year War , and killed his most trusted general at Peralejo . Campos tried the same strategy he had employed in the Ten Years ' War , constructing a broad belt
across the island , called the trocha , about 80 km long and 200 m wide . This defense line was to confine rebel activities to the eastern provinces . The belt
was developed along a railroad from Jucaro in the south to Morón in the north .
</item 5>

<item 6>
Cuban War of Independence
Campos built fortifications along this railroad at various points , and at intervals , 12 meters of posts and 400 meters of barbed wire . In addition , booby
traps were placed at locations most likely to be attacked . The rebels believed they had to take the war to the western provinces of Matanzas , Havana and Pinar
del Rio , where the island 's government and wealth were located . The Ten - Year War had failed because it had not managed to proceed beyond the eastern
provinces . In a successful cavalry campaign overcoming the trochas , the revolutionaries invaded every province . Surrounding all larger cities and well -
fortified towns , they arrived at the westernmost tip of the island on January 22 , 1896 , exactly three months after the invasion near Baraguá . Campos was
replaced by Gen. Valeriano Weyler . He reacted to the rebels ' successes by introducing terror methods : periodic executions , mass exile of residents and
forced concentration of them in certain cities or areas , and destruction of farms and crops .
</item 6>

<item 7>
Cuban War of Independence
On December 10 , 1898 , the United States and Spain signed the Treaty of Paris , which recognized Cuban independence . Although the Cubans had participated in
the liberation efforts , the United States prevented Cuba from participating in the Paris peace talks and signing the treaty . The treaty set no time limit for
U.S. occupation and the Isle of Pines was excluded from Cuba . The treaty officially granted Cuba 's independence , but U.S. General William R. Shafter refused
to allow Cuban General Calixto García and his rebel forces to participate in the surrender ceremonies in Santiago de Cuba . Analysis Most Spanish historians
argue that the insurgency could not have succeeded on its own . Cuban historians argue the Cubans were on the verge of winning in 1898 and needed no outside
help . See also José Semidei Rodríguez Juan Ríus Rivera References Jump up ^ `` Liberty , Equality , Power : A History of the American People , Volume II :
Since 1863 , Concise Edition '' ^ Jump up to : Clodfelter ( 2017 ) .
</item 7>

<item 8>
Cuban War of Independence
Granma Guantánamo Holguín Isla de la Juventud Las Tunas Matanzas Mayabeque Pinar del Río Sancti Spíritus Santiago de Cuba Villa Clara Other Almendares River
Earthquakes List of islands Sierra Maestra Tropical cyclones World Heritage Sites Governance Security Economy Governance Armed Forces Castroism Constitution
Elections Foreign relations Law Politics Presidency Cuba -- United States relations Bay of Pigs Invasion Brothers to the Rescue Commission for Assistance to a
Free Cuba Coordination of United Revolutionary Organizations Cuban American Cuban - American lobby Cuban dissident movement Cuban Five Cuban Missile Crisis
Elián González affair Fair Play for Cuba Committee Guantanamo Bay Naval Base Helms -- Burton Act Cuba -- United States hijackings Luis Posada Carriles Mariel
boatlift Orlando Bosch Operation Northwoods Operation Peter Pan Platt Amendment Spanish -- American War United States ambassador United States embargo United
States Interests Section Political parties Current Communist Party Christian Democratic Democratic Social - Revolutionary Democratic Socialist Current
Democratic Solidarity Liberal Liberal Movement Social Democratic Co-ordination Former Auténtico Cuban National Democratic Union Independent Republican Ortodoxo
Popular Socialist Republican ( Havana ) Security Military Cuban Revolutionary Armed Forces ( MINFAR ) Air Force Army Navy Territorial Troops Militia Law
enforcement National
</item 8>

<item 9>
Cuban War of Independence
territory ; five were intercepted at sea by the U.S. Navy , and four by the Spanish Navy ; two were wrecked ; one was driven back to port by storm ; the fate of
another is unknown . Martí was killed shortly after landing on May 19 , 1895 , at Dos Rios , but Máximo Gomez and Antonio Maceo fought on , taking the war to
all parts of Oriente . By the end of June , all of Camagüey was at war . Based on new research in Cuban sources , historian John Lawrence Tone demonstrated that
Gomez and Maceo were the first to force the civilian forces to choose sides . `` Either they relocated to the east side of the islands , where the Cubans
controlled the mountainous terrain , or they would be accused of supporting the Spanish and be subject to immediate trial and execution . '' Continuing west ,
they were joined by 1868 war veterans , such as Polish internationalist General Carlos Roloff and Serafín Sánchez in Las Villas , who brought weapons , men and
experience to the revolutionaries ' arsenal .
</item 9>

<item 10>
Cuban War of Independence
The insurrection began on February 24 , 1895 , with uprisings all across the island . In Oriente , the most important ones took place in Santiago , Guantánamo ,
Jiguaní , San Luis , El Cobre , El Caney , Alto Songo , Bayate , and Baire . The uprisings in the central part of the island , such as Ibarra , Jagüey Grande ,
and Aguada , suffered from poor coordination and failed ; the leaders were captured , some of them deported and some executed . In the province of Havana , the
insurrection was discovered before it was underway , and authorities detained its leaders . The insurgents further west in Pinar del Río were ordered by rebel
leaders to wait . On April 1 and 11 , 1895 , the main Mambi leaders landed on two expeditions in Oriente : Major General Antonio Maceo along with 22 members
near Baracoa , and José Martí , Máximo Gómez and 4 other members in Playitas .
</item 10>

<item 11>
Cuban War of Independence
Republic of Cuba ( 1902 -- 1959 ) Cuban Pacification ( 1906 -- 1909 ) Negro Rebellion ( 1912 ) Sugar Intervention ( 1917 -- 1922 ) Cuban Revolution ( 1953 --
1959 ) Republic of Cuba ( 1959 -- ) Bay of Pigs Invasion Cuban Missile Crisis Intervention in Angola Special Period Cuban Thaw Timeline Topical Military history
Cuba portal The Cuban War of Independence ( Spanish : Guerra de Independencia cubana , 1895 -- 98 ) was the last of three liberation wars that Cuba fought
against Spain , the other two being the Ten Years ' War ( 1868 -- 1878 ) and the Little War ( 1879 -- 1880 ) . The final three months of the conflict escalated
to become the Spanish -- American War , with United States forces being deployed in Cuba , Puerto Rico , and the Philippine Islands against Spain . Historians
disagree as to the extent that United States officials were motivated to intervene for humanitarian reasons but agree that yellow journalism exaggerated
atrocities attributed to Spanish forces against Cuban civilians .
</item 11>

<item 12>
Cuban War of Independence
Forces ( MINFAR ) Air Force Army Navy Territorial Troops Militia Law enforcement National Revolutionary Police Force Intelligence Dirección General de
Inteligencia Military Counterintelligence Directorate Economy Agriculture Agrarian reform Cooperatives Central bank Peso ( currency ) Convertible peso
International rankings Telecommunications Tourism Transport airline Society Culture Society Censorship Committees for the Defense of the Revolution Education
Health care Human rights LGBT LGBT history Women Language Rationing Scouting and Guiding Sociolismo Culture Art Cinema Cuisine Internet Literature Media
Newspapers TV Music Musical theater Festivals Public holidays Radio Religion Santería Sport baseball boxing football Universities Demographics People
Demographics Cubans Afro - Cubans Americans Cape Verdean Chinese Ciboney Filipino French German Haitian Isleños Italian Japanese Jews Koreans Lebanese Mexicans
Spanish White People By name Desi Arnaz Fulgencio Batista Leo Brouwer Fidel Castro Raúl Castro Celia Cruz Ibrahim Ferrer Osmani García Máximo Gómez Elián
González Nicolás Guillén José Martí Pablo Milanés Omara Portuondo Silvio Rodríguez Compay Segundo Félix Varela By occupation Architects Artists Athletes
baseball players Painters abstract Writers women Retrieved from `` https://en.wikipedia.
</item 12>

<item 13>
Cuban War of Independence
Around that time , Spanish forces in Cuba numbered about 80,000 , of which 20,000 were regular troops and 60,000 were Spanish and Cuban volunteer militia . The
latter were a locally enlisted force that took care of most of the `` guard and police '' duties on the island . Wealthy landowners would `` volunteer '' a
number of their slaves to serve in this force , which was under local control as militia and not under official military command . By December , Spain had sent
98,412 regular troops to the island , and the colonial government increased the Volunteer Corps to 63,000 men . By the end of 1897 , there were 240,000 regulars
and 60,000 irregulars on the island . The revolutionaries were far outnumbered . The Mambises were named after the Negro Spanish officer , Juan Ethninius Mamby
who joined the Dominican fight for independence in 1844 . The Spanish soldiers referred to the insurgents in the Dominican Republic as `` the men of Mamby '' or
`` Mambies '' .
</item 13>

<item 14>
Cuban War of Independence
As the war went on , the major obstacle to Cuban success was weapons supply . Although weapons and funding came from within the Cuban exile community and
supporters in the United States , the supply operation violated American laws . These were enforced by the U.S. Coast Guard : of 71 attempted re-supply missions
, only 27 got through ; 5 were stopped by the Spanish , but 33 were stopped by the U.S. Coast Guard . In 1897 , the liberation army maintained a privileged
position in Camagüey and Oriente , where the Spanish controlled only a few cities . Spanish Liberal leader Práxedes Mateo Sagasta admitted in May 1897 : ``
After having sent 200,000 men and shed so much blood , we do n't own more land on the island than what our soldiers are stepping on '' . The rebel force of
3,000 defeated the Spanish in various encounters , such as the Battle of La Reforma , and forcing the surrender of Las Tunas on August 30 . The Spaniards were
kept on the defensive . Las Tunas had been guarded by over 1,000 well - armed and well - supplied men .
</item 14>

<item 15>
Cuban War of Independence
Weyler 's methods reached their height on October 21 , 1896 , when he ordered all countryside residents and their livestock to gather within eight days in
various fortified areas and towns occupied by his troops . Death of Maceo in 1896 Hundreds of thousands of people had to leave their homes and were subjected to
appalling and inhumane conditions in the crowded towns and cities . Together with the forced reconcentrations done by the rebels in the eastern provinces , it
is estimated that 25 to 30 percent of the civilian population subjected to it died during the three years of warfare . Using a variety of sources , Tone
estimates that civilian losses totaled 155,000 to 170,000 deaths , representing nearly 10 percent of the total population . Starting in the early 1880s , Spain
had also suppressed an independence movement in the Philippines , which was intensifying . In effect , Spain was now fighting two wars , a heavy burden on its
economy . In 1896 it turned down offers in secret negotiations by the United States to buy Cuba from Spain . Maceo was killed December 7 , 1896 , in Havana
province while returning from the west .
</item 15>

<item 16>
Cuban War of Independence
Blaine 's vision did not allow the existence of an independent Cuba . `` Martí noticed with alarm the movement to annex Hawaii , viewing it as establishing a
pattern for Cuba ... '' War This section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced
material may be challenged and removed . ( February 2012 ) ( Learn how and when to remove this template message ) On December 25 , 1894 , three ships ; the
Lagonda , the Almadis and the Baracoa , set sail for Cuba from Fernandina Beach , Florida , loaded with soldiers and weapons . Two of the ships were seized by
US authorities in early January , but the proceedings went ahead . Not to be dissuaded , on March 25 , Martí presented the Manifesto of Montecristi , which
outlined the policy for Cuba 's war of independence : The war was to be waged by blacks and whites alike ; Participation of all blacks was crucial for victory ;
Spaniards who did not object to the war effort should be spared , Private rural properties should not be damaged ; and The revolution should bring new economic
life to Cuba .
</item 16>

<item 17>
Cuban War of Independence
His goal was revolution in order to achieve independence from Spain . Martí lobbied against the U.S. annexation of Cuba , which was desired by some politicians
in both the U.S. and Cuba . After deliberations with patriotic clubs across the United States , the Antilles and Latin America , `` El Partido Revolucionario
Cubano '' ( The Cuban Revolutionary Party ) was in a state of pendency and was affected by a growing fear that the U.S. government would try to annex Cuba
before the revolution could liberate the island from Spain '' . A new trend of aggressive U.S. `` influence '' was expressed by Secretary of State James G.
Blaine 's suggestion that all of Central and South America would some day fall to the U.S. : `` That rich island '' , Blaine wrote on 1 December 1881 , `` the
key to the Gulf of Mexico , is , though in the hands of Spain , a part of the American commercial system ... If ever ceasing to be Spanish , Cuba must
necessarily become American and not fall under any other European domination '' . Blaine 's vision did not allow the existence of an independent Cuba .
</item 17>

<item 18>
Cuban War of Independence
The American cry of the hour became , Remember the Maine , To Hell with Spain ! The decisive event was probably the speech of Senator Redfield Proctor ,
delivered on March 17 , 1898 , analyzing the situation and concluding that war was the only answer . The business and religious communities switched sides ,
leaving McKinley and Reed almost alone in their opposition to the war . `` Faced with a revved up , war - ready population , and all the editorial encouragement
the two competitors could muster , the United States jumped at the opportunity to get involved and showcase its new steam - powered Navy '' . On April 11 ,
McKinley asked Congress for authority to send American troops to Cuba for the purpose of ending the civil war there . On April 19 , Congress passed joint
resolutions ( by a vote of 311 to 6 in the House and 42 to 35 in the Senate ) supporting Cuban independence and disclaiming any intention to annex Cuba ,
demanding Spanish withdrawal , and authorizing the president to use as much military force as he thought necessary to help Cuban patriots gain independence from
Spain .
</item 18>

<item 19>
Cuban War of Independence
As stipulated at the Jimaguayü Assembly two years earlier , a second Constituent Assembly met in La Yaya , Camagüey , on October 10 , 1897 . The newly adopted
constitution provided that military command was to be subordinated to civilian rule . The government was confirmed , naming Bartolomé Masó President and Domingo
Méndez Capote Vice President . Madrid decided to change its policy towards Cuba , and replaced Weyler . It also drew up a colonial constitution for Cuba and
Puerto Rico , and installed a new government in Havana . But with half the country out of its control and the other half in arms , the colonial government was
powerless and these changes were rejected by the rebels . The Maine incident Main article : USS Maine ( ACR - 1 ) Wreckage of the Maine , 1898 The Cuban
struggle for independence had captured the American imagination for years . Some newspapers had agitated for US intervention , especially because of its large
financial investment , and featured sensational stories of Spanish atrocities against the native Cuban population , which were exaggerated for propaganda . Such
coverage continued after Spain had replaced Weyler and changed its policies .
</item 19>

<item 20>
Cuban War of Independence
Chapel Hill : University of North Carolina excerpt and text search Trask , David F. The War with Spain in 1898 ( 1996 ) ch 1 excerpt and text search Cuba topics
History Pre-Revolution Timeline Colonial governors Slavery Ten Years ' War Little War Cuban War of Independence Sinking of the USS Maine Spanish -- American War
Platt Amendment World War I Republic 1932 hurricane World War II Revolution Post-Revolution Escambray Rebellion Bay of Pigs Invasion Cuban Missile Crisis Cuban
intervention in Angola Mariel boatlift Special Period Fidel 's transfer of power United States -- Cuban thaw Cities History of Havana Timeline Other cities
Timelines : Camagüey , Cienfuegos , Guantánamo , Holguín , Matanzas , Santiago de Cuba Geography Cities Bayamo Camagüey Ciego de Ávila Cienfuegos Guantánamo
Havana Holguín Las Tunas Matanzas Pinar del Río Sancti Spíritus Santa Clara Santiago de Cuba Provinces Artemisa Camagüey Ciego de Ávila Cienfuegos Ciudad de La
Habana Granma Guantánamo Holguín Isla de la Juventud Las Tunas
</item 20>
=== END ITEM id=266f533e9b05466b ===

=== ITEM id=3450afe0a60c4125 ===
Gold sentences and facts:
Sentence 0: Minersville School District v. Gobitis, 310 U.S. 586 (1940) , was a decision by the Supreme Court of the United States involving the religious rights of public school students under the First Amendment to the United States Constitution.
  Fact 0.0: Minersville School District v. Gobitis, 310 U.S. 586 (1940), was a decision by the Supreme Court of the United States.
  Fact 0.1: Minersville School District v. Gobitis involved the religious rights of public school students.
  Fact 0.2: Minersville School District v. Gobitis involved religious rights under the First Amendment to the United States Constitution.
Sentence 1: Gravel v. United States, 408 U.S. 606 (1972), was a case regarding the protections offered by the Speech or Debate Clause of the United States Constitution.
  Fact 1.0: Gravel v. United States, 408 U.S. 606 (1972), was a case.
  Fact 1.1: Gravel v. United States concerned the protections offered by the Speech or Debate Clause of the United States Constitution.

Retrieved items:
<item 1>
Owasso Independent School District v. Falvo
Owasso Independent School District v. Falvo, 534 U.S. 426 (2002) , was a case in which the United States Supreme Court held in favor of the school district that
students scoring each other's tests and calling out the grades do not violate the Family Educational Rights and Privacy Act of 1974 (FERPA).

 Justice Kennedy wrote the opinion for the unanimous court.

 Justice Scalia wrote a concurring opinion in which he agreed with the ruling, but took issue with parts of Kennedy's opinion.
</item 1>

<item 2>
Forest Grove School District v. T. A.
Forest Grove School District v. T. A., 557 U.S. 230 (2009), is a case in which the United States Supreme Court held that the Individuals with Disabilities
Education Act (IDEA) authorizes reimbursement for private special education services when a public school fails to provide a "free appropriate public education"
(FAPE) and the private school placement is appropriate, regardless of whether the child previously received special education services through the public
school.
</item 2>

<item 3>
Safford Unified School District v. Redding
Safford Unified School District v. Redding, 557 U.S. 364 (2009) , was a United States Supreme Court case in which the Court held that a strip search of a middle
schooler violated the Fourth Amendment to the United States Constitution where the school lacked reasons to suspect either that the drugs (Ibuprofen) presented
a danger or that they were concealed in her underwear.

 The court also held, however, that because this was not clearly established law prior to the court's decision, the officials involved were shielded from
liability by qualified immunity.
</item 3>

<item 4>
Idaho v. Coeur d'Alene Tribe of Idaho
Idaho v. Coeur d'Alene Tribe of Idaho, 521 U.S. 261 (1997), was a United States Supreme Court case in which the Court held that the Coeur d'Alene Tribe could
not maintain an action against the state of Idaho to press its claim to Lake Coeur d'Alene due to the state's Eleventh Amendment immunity from suit,
notwithstanding the exception recognized in "Ex parte Young".

 The case was an important precedent for aboriginal title in the United States and sovereign immunity in the United States.
</item 4>

<item 5>
Henry W. Sawyer
Henry Washington Sawyer III (December 23, 1918 – July 31, 1999) was an American lawyer, civil rights activist, and Democratic politician.

 Born in Philadelphia, he served in World War II and attended the University of Pennsylvania Law School.

 Sawyer worked as a corporate lawyer but is best known for his advocacy of civil liberties, especially in First Amendment cases.

 In "Abington School District v. Schempp" and "Lemon v. Kurtzman", he successfully argued cases before the Supreme Court of the United States that became the
basis for all modern Establishment Clause jurisprudence.

 He pursued civil rights causes in Philadelphia and in the South during the Civil Rights movement of the 1960s.

 He also served a four-year term on Philadelphia City Council, where he worked for civil service reform and to increase the amount of public art in the city.
</item 5>

<item 6>
Elk Grove Unified School District v. Newdow
Elk Grove Unified School District v. Newdow, 542 U.S. 1 (2004), was a case decided by the U.S. Supreme Court.

 The lawsuit, originally filed as Newdow v. United States Congress, Elk Grove Unified School District, et al. in 2000, led to a 2002 ruling by the United States
Court of Appeals for the Ninth Circuit that the words "under God" in the Pledge of Allegiance are an endorsement of religion and therefore violate the
Establishment Clause of the First Amendment to the United States Constitution.

 After an initial decision striking the congressionally added "one nation under God" language, [Newdow v. U.S. Congress, 292 F.3d 597 (9th Cir.

 2002), the superseding opinion on denial of rehearing en banc was more limited, holding that compelled recitation of the language by school teachers to
students was invalid.

 [328 F.3d 466 (9th Cir.

 2003).
</item 6>

<item 7>
Dannel McCollum
Dannel McCollum was the mayor of Champaign, Illinois from 1987-1999.

 He is the author of the book "The Lord Was Not on Trial" about his mother Vashti McCollum's landmark 1948 Supreme Court case McCollum v. Board of Education,
which struck down religious education in public schools.

 He also wrote the book "Remembering Champaign County".
</item 7>

<item 8>
Criminal law in the Waite Court
Notable cases include "United States v. Cruikshank" (1875), "United States v. Reese" (1875), "Reynolds v. United States" (1878), "Wilkerson v. Utah" (1879), the
"Trade-Mark Cases" (1879), "Strauder v. West Virginia" (1880), "Pace v. Alabama" (1883), "United States v. Harris" (1883), "Ex parte Crow Dog" (1883), "Hurtado
v. California" (1884), "Clawson v. United States" (1885), "Yick Wo v. Hopkins" (1886), "United States v. Kagama" (1886), "Ker v. Illinois" (1886), and "Mugler
v. Kansas" (1887).
</item 8>

<item 9>
Leviathan Mine
Leviathan Mine is a United States superfund site (CERCLIS ID: CAD98067685) at an abandoned open-pit sulfur mine located in Alpine County, California.

 The mine is located at on the eastern slope of the Sierra Nevada at about 7,000 ft elevation, 6 mi east of Markleeville and 24 mi southeast of Lake Tahoe.

 The mine site comprises approximately 250 acre of land surrounded by the Toiyabe National Forest, which is only accessible a few months a year.

 The approximately 22 million tons of sulfur ore-containing crushed rock at the mine are responsible for contaminating the Leviathan and Aspen Creek, which join
with Mountaineer Creek to form Bryant Creek which ultimately empties into the East Fork of the Carson River.

 These water bodies are listed as 303(d) impaired.

 The site location is seismically active.
</item 9>

<item 10>
Gravel v. United States
Gravel v. United States, 408 U.S. 606 (1972), was a case regarding the protections offered by the Speech or Debate Clause of the United States Constitution.

 In the case, the Supreme Court of the United States held that the privileges and immunities of the Constitution's Speech or Debate Clause enjoyed by members of
Congress also extend to Congressional aides, but not to activity outside the legislative process.
</item 10>

<item 11>
Franklin-Creighton Mine
The Franklin-Creighton Mine was a Georgia Gold Rush gold mine located off what is now Yellow Creek Road in the town of Ball Ground in Cherokee County, Georgia.

 The mine, located along the Etowah River, was initially known as the Franklin Mine because it was started by a widow, Mrs. Mary G. Franklin, who obtained a 40
acre lot in the Gold Lottery of 1832.

 Around 1883, the mine became known as the Creighton Mine or the Franklin-Creighton Mine.

 This mine was one of the most productive and continued to operate many years after other area mines had ceased operations.

 Some estimate that it was yielding $1000 per day in 1893 and others place its total production after 1880 at as much as $1,000,000.

 The mine was shut down in 1913 as a result of a collapsed shaft which caused the mine to flood.
</item 11>

<item 12>
Criminal law in the Chase Court
The Chase Court (1864–1873) issued thirty-five opinions in criminal cases over nine years, at a significantly higher rate than the Marshall Court or Taney Court
before it.

 Notable such cases include "Ex parte Milligan" (1866), "Pervear v. Massachusetts" (1866), "Ex parte McCardle" (1867, 1869), "Ex parte Yerger" (1868), and
"United States v. Kirby" (1868).
</item 12>

<item 13>
Cedar Rapids Community School Dist. v. Garret F.
Cedar Rapids Community School District v. Garret F., 526 U.S. 66 (1999) , was a United States Supreme Court case in which the Court ruled that the related
services provision in the Individuals with Disabilities Education Act (IDEA) required public school districts to fund "continuous, one-on-one nursing care for
disabled children" despite arguments from the school district concerning the costs of the services."

 The judges relied heavily on Irving Independent School Dist.

 v. Tatro, 468 U. S. 883 (1984).

 Under the Court's reading of the IDEA's relevant provisions, medical treatments such as suctioning, ventilator checks, catheterization, and others which can be
administered by non-physician personnel come within the parameters of the special education law's related services.

 Disability advocates considered the Court decision to be a "substantial victory for families of children with disabilities."

 Amendments were made in the Education Flexibility Partnership Act of 1999 to increase IDEA funding as a result of the case.
</item 13>

<item 14>
Seminole Tribe of Florida v. Florida
Seminole Tribe of Florida v. Florida, 517 U.S. 44 (1996) , was a United States Supreme Court case which held that Article One of the U.S. Constitution did not
give the United States Congress the power to abrogate the sovereign immunity of the states that is further protected under the Eleventh Amendment.

 Such abrogation is permitted where it is necessary to enforce the rights of citizens guaranteed under the Fourteenth Amendment as per "Fitzpatrick v. Bitzer"
427 U.S. 445 (1976).

 The case also held that the doctrine of "Ex parte Young", 209 U.S. 123 (1908), which allows state officials to be sued in their official capacity for
prospective injunctive relief, was inapplicable under these circumstances, because any remedy was limited to the one that Congress had provided.
</item 14>

<item 15>
Criminal law in the Waite Court
During the tenure of Morrison Waite as Chief Justice of the Supreme Court of the United States (March 4, 1874 through March 23, 1888), the Supreme Court heard
an unprecedented volume and frequency of criminal cases.

 In just fourteen years, the Court heard 106 criminal cases, almost as many cases as the Supreme Court had heard in the period from its creation to the
appointment of Waite as Chief Justice.
</item 15>

<item 16>
Abington School District v. Schempp
Abington School District v. Schempp, 374 U.S. 203 (1963) , was a United States Supreme Court case in which the Court decided 8–1 in favor of the respondent,
Edward Schempp, and declared school-sponsored Bible reading in public schools in the United States to be unconstitutional.

 The Chief Justice of the Supreme Court during this case was Earl Warren.
</item 16>

<item 17>
Minersville School District v. Gobitis
Minersville School District v. Gobitis, 310 U.S. 586 (1940) , was a decision by the Supreme Court of the United States involving the religious rights of public
school students under the First Amendment to the United States Constitution.

 The Court ruled that public schools could compel students—in this case, Jehovah's Witnesses—to salute the American Flag and recite the Pledge of Allegiance
despite the students' religious objections to these practices.

 This decision led to increased persecution of Witnesses in the United States.

 The Supreme Court overruled this decision a mere three years later, in "West Virginia State Board of Education v. Barnette", 319 U.S. 624 (1943).
</item 17>

<item 18>
Duncan v. Kahanamoku
Duncan v. Kahanamoku, 327 U.S. 304 (1946), was a decision by the United States Supreme Court.

 It is often associated with the Japanese exclusion cases ("Hirabayashi v. United States", "Korematsu v. United States" and "Ex parte Endo") because it involved
wartime curtailment of fundamental civil liberties under the aegis of military authority, though in this case neither the plaintiff nor the nominal defendant
were Japanese.
</item 18>

<item 19>
McCollum v. Board of Education
McCollum v. Board of Education, 333 U.S. 203 (1948), was a landmark 1948 United States Supreme Court case related to the power of a state to use its
tax-supported public school system to aid religious instruction.

 The case was a test of the separation of church and state with respect to education.
</item 19>

<item 20>
Bethel School District v. Fraser
Bethel School District v. Fraser, 478 U.S. 675 (1986), was a landmark decision by the United States Supreme Court involving free speech in public schools.

 High school student Matthew Fraser was suspended from school in the Bethel School District for making a speech including sexual double entendres at a school
assembly.

 The Supreme Court held that his suspension did not violate the First Amendment.
</item 20>
=== END ITEM id=3450afe0a60c4125 ===
